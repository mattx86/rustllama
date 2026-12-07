//! Model lifetime: on-demand loading and keep-alive (Ollama's `keep_alive`).
//!
//! A request that names a model which is not loaded — one the keep-alive unloaded, the
//! default included, or any model in the cache — loads it through the server's
//! [`ModelLoader`] (the `serve` startup load, installed by `cli::serve`), so it comes
//! back exactly as it was first loaded. Each loaded model carries a keep-alive (the last
//! request's, else `[server].keep_alive`; default never) and the time it was last seen
//! in use; a reaper unloads the ones idle past it. A model is in use while anything
//! holds its `ServingModel` or a request permit (both hold its `pending` counter).
//!
//! An unload gives the memory back once the model's last request has finished: the
//! dedup table's dead entries, the device weight copies (keyed by host address, they
//! were only cleared by the next load — an unloaded 4B model kept 7.2 GB of VRAM), and
//! the freed heap pages.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use rustllama_config::KeepAlive;
use serde_json::Value;

use crate::{match_model_name, AppState, Registry, ServingModel};

/// Loads a model the way the server's startup does (installed by `cli::serve`): what an
/// on-demand load and `POST /v1/models/load` go through, so a model comes back exactly
/// as it was first loaded (context size, KV type, placement, speculative and adapter
/// setup). The future runs on a blocking-pool thread (a load blocks for seconds).
pub type ModelLoader = Arc<
    dyn Fn(
            ModelLoadRequest,
        )
            -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ServingModel, String>>>>
        + Send
        + Sync,
>;

/// What to load, plus the overrides `POST /v1/models/load` takes (each `None` = what the
/// startup load would use: config, then tuner winners).
#[derive(Clone, Debug, Default)]
pub struct ModelLoadRequest {
    pub path: PathBuf,
    pub ctx_size: Option<usize>,
    pub batch_size: Option<u32>,
    pub kv_dtype: Option<String>,
}

/// Keep-alive state of one loaded model.
pub(crate) struct ModelLife {
    pub(crate) keep_alive: KeepAlive,
    /// When the model was last seen in use: handed to a request, or found busy by the
    /// reaper. The keep-alive runs from here.
    pub(crate) idle_since: Instant,
}

/// Why a request's model could not be served.
#[derive(Debug)]
pub enum ResolveError {
    /// No loaded model, and nothing on disk the name selects.
    NotFound,
    /// Found on disk, but the load failed.
    LoadFailed(String),
}

impl ResolveError {
    /// The OpenAI-shaped error (404 `model_not_found`, or 500 for a failed load).
    pub fn into_openai(self, requested: Option<&str>) -> Response {
        match self {
            Self::NotFound => crate::model_not_found(requested),
            Self::LoadFailed(e) => crate::openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                e,
                "server_error",
                Some("model_load_failed"),
            ),
        }
    }

    /// The Ollama-shaped error (`{"error": …}`).
    pub fn into_ollama(self, requested: Option<&str>) -> Response {
        match self {
            Self::NotFound => crate::ollama::ollama_model_not_found(requested),
            Self::LoadFailed(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({ "error": e })),
            )
                .into_response(),
        }
    }
}

/// A request's `keep_alive` (Ollama: a number of seconds or a duration string).
/// Malformed = `None` (the server's keep-alive).
pub fn keep_alive_from_json(v: Option<&Value>) -> Option<KeepAlive> {
    match v? {
        Value::Number(n) => rustllama_config::keep_alive_secs(n.as_f64()?),
        Value::String(s) => rustllama_config::parse_keep_alive(s),
        _ => None,
    }
}

/// How often the reaper looks for expired models (a `keep_alive` of 0 unloads within
/// this of the request's end).
const REAP_INTERVAL: Duration = Duration::from_millis(500);

/// How long a release waits for an unloaded model's last request before reclaiming
/// anyway (a stuck holder must not pin the device memory of every later unload).
const RELEASE_WAIT_MAX: Duration = Duration::from_secs(600);

/// Hand `id` to a request: restart its keep-alive and set it to `keep_alive` (the
/// request's), else the server's.
pub(crate) fn touch(g: &mut Registry, id: &str, keep_alive: Option<KeepAlive>) {
    let keep_alive = keep_alive.unwrap_or(g.keep_alive);
    g.life.insert(
        id.to_string(),
        ModelLife {
            keep_alive,
            idle_since: Instant::now(),
        },
    );
}

impl AppState {
    /// Install the on-demand loader (see [`ModelLoader`]). Without one, requests resolve
    /// loaded models only and the keep-alive never unloads anything (nothing could bring
    /// a model back).
    pub fn with_model_loader(mut self, loader: ModelLoader) -> Self {
        self.loader = Some(loader);
        self
    }

    /// Whether an on-demand loader is installed.
    pub fn has_model_loader(&self) -> bool {
        self.loader.is_some()
    }

    /// The server-wide keep-alive (`[server].keep_alive`). Applies to every model from
    /// its next request on.
    pub async fn set_default_keep_alive(&self, keep_alive: KeepAlive) {
        self.inner.write().await.keep_alive = keep_alive;
    }

    /// Remember where `id` was loaded from: an unloaded model (the default included) is
    /// loaded again from here by the next request naming it.
    pub async fn note_source(&self, id: &str, path: PathBuf) {
        self.inner
            .write()
            .await
            .sources
            .insert(id.to_string(), path);
    }

    /// Models this server loaded and has since unloaded, with where they came from: a
    /// request naming one loads it again.
    pub async fn known_sources(&self) -> Vec<(String, PathBuf)> {
        let g = self.inner.read().await;
        g.sources
            .iter()
            .filter(|(id, _)| !g.models.contains_key(*id))
            .map(|(id, p)| (id.clone(), p.clone()))
            .collect()
    }

    /// Unload `id` now if no request is using it, else once its requests finish (its
    /// keep-alive set to zero). Inert without a loader: nothing could bring it back.
    pub(crate) async fn unload_when_idle(&self, id: &str) {
        if self.loader.is_none() {
            return;
        }
        let removed = {
            let mut g = self.inner.write().await;
            let Some(sm) = g.models.get(id) else {
                return;
            };
            let busy = Arc::strong_count(&sm.pending) > 1;
            touch(&mut g, id, Some(KeepAlive::For(Duration::ZERO)));
            if busy {
                return;
            }
            g.life.remove(id);
            g.models.remove(id)
        };
        if let Some(sm) = removed {
            tracing::info!(model = %id, "keep_alive 0: model unloaded");
            self.release_models(vec![sm]);
        }
    }

    /// When `id` would be unloaded for being idle: `None` = never (or not loaded).
    pub async fn expires_in(&self, id: &str) -> Option<Duration> {
        let g = self.inner.read().await;
        if self.loader.is_none() || !g.models.contains_key(id) {
            return None;
        }
        let life = g.life.get(id)?;
        match life.keep_alive {
            KeepAlive::Forever => None,
            KeepAlive::For(d) => Some(d.saturating_sub(life.idle_since.elapsed())),
        }
    }

    /// Resolve a generation request's `model`, loading it on demand, and restart its
    /// keep-alive (`keep_alive`: the request's own, else the server's).
    ///
    /// Order: a loaded model (exact id, or the name rules of [`match_model_name`]); a
    /// `base:adapter` whose base is loaded with the adapter resident (P11: the adapter
    /// comes back as `Some`); a model on disk — an unloaded model's remembered source,
    /// or a cached GGUF / MLX directory / hub ref — loaded now. An empty `model` is the
    /// default, loaded again if the keep-alive unloaded it.
    pub async fn resolve_with_lora(
        &self,
        model_id: Option<&str>,
        keep_alive: Option<KeepAlive>,
    ) -> Result<(ServingModel, Option<String>), ResolveError> {
        if let Some(sm) = self.resolve_touch(model_id, keep_alive).await {
            return Ok((sm, None));
        }
        if let Some((base, adapter)) = model_id.and_then(|m| m.rsplit_once(':')) {
            if let Some(sm) = self.resolve_touch(Some(base), keep_alive).await {
                if sm.engine.has_lora_adapter(adapter) {
                    return Ok((sm, Some(adapter.to_string())));
                }
            }
        }
        self.load_on_demand(model_id, keep_alive)
            .await
            .map(|sm| (sm, None))
    }

    /// [`Self::resolve`] that also restarts the model's keep-alive.
    async fn resolve_touch(
        &self,
        model_id: Option<&str>,
        keep_alive: Option<KeepAlive>,
    ) -> Option<ServingModel> {
        let sm = self.resolve(model_id).await?;
        touch(&mut *self.inner.write().await, &sm.model_id, keep_alive);
        Some(sm)
    }

    /// Load the model `model_id` selects from disk (see [`Self::resolve_with_lora`]).
    async fn load_on_demand(
        &self,
        model_id: Option<&str>,
        keep_alive: Option<KeepAlive>,
    ) -> Result<ServingModel, ResolveError> {
        let Some(loader) = self.loader.clone() else {
            return Err(ResolveError::NotFound);
        };
        let Some(path) = self.find_source(model_id).await else {
            return Err(ResolveError::NotFound);
        };
        let _one_load = self.load_lock.clone().lock_owned().await;
        // Loaded by another request while this one waited.
        if let Some(sm) = self.resolve_touch(model_id, keep_alive).await {
            return Ok(sm);
        }
        tracing::info!(model = ?model_id, path = %path.display(), "loading model on demand");
        let sm = run_loader(
            loader,
            ModelLoadRequest {
                path: path.clone(),
                ..Default::default()
            },
        )
        .await
        .map_err(|e| {
            tracing::warn!(path = %path.display(), error = %e, "on-demand model load failed");
            ResolveError::LoadFailed(e)
        })?;
        let id = sm.model_id.clone();
        self.note_source(&id, path).await;
        self.upsert(sm.clone()).await;
        touch(&mut *self.inner.write().await, &id, keep_alive);
        Ok(sm)
    }

    /// The file / directory a request's `model` names when it is not loaded: the
    /// default's source for an empty name; else, by the [`match_model_name`] rules over
    /// every model this server has loaded and every cached one (exact, then a unique
    /// prefix), or a pulled hub ref `owner/repo:file`. Never an arbitrary path: a request
    /// body does not get to open files on the host.
    async fn find_source(&self, model_id: Option<&str>) -> Option<PathBuf> {
        let known: Vec<(String, PathBuf)> = {
            let g = self.inner.read().await;
            match model_id {
                None | Some("") => return g.sources.get(&g.default_id).cloned(),
                Some(_) => g
                    .sources
                    .iter()
                    .map(|(id, p)| (id.clone(), p.clone()))
                    .collect(),
            }
        };
        let name = model_id?;
        let cache = rustllama_hub::default_cache_dir();
        if let Some(cache) = cache.as_deref() {
            if let Ok(href) = rustllama_hub::HubRef::parse(name) {
                let p = href.local_path(cache);
                if p.exists() {
                    return Some(p);
                }
            }
        }
        let mut cands = known;
        if let Some(cache) = cache.as_deref() {
            for m in rustllama_hub::list_cached_models(cache).unwrap_or_default() {
                if !cands.iter().any(|(n, _)| *n == m.name) {
                    cands.push((m.name, m.path));
                }
            }
        }
        let names: Vec<String> = cands.iter().map(|(n, _)| n.clone()).collect();
        let hit = match_model_name(name, names.iter())?;
        cands.into_iter().find(|(n, _)| *n == hit).map(|(_, p)| p)
    }

    /// Load `req` through the installed loader, one load at a time (also with
    /// [`Self::reclaim_device_memory`]). `Err` when no loader is installed.
    pub async fn load_with_loader(&self, req: ModelLoadRequest) -> Result<ServingModel, String> {
        let loader = self
            .loader
            .clone()
            .ok_or_else(|| "no model loader installed".to_string())?;
        let _one_load = self.load_lock.clone().lock_owned().await;
        run_loader(loader, req).await
    }

    /// Start the keep-alive reaper: every [`REAP_INTERVAL`] it marks busy models as used
    /// now and unloads those idle past their keep-alive. Inert without a loader.
    pub fn spawn_keep_alive_reaper(&self) {
        if self.loader.is_none() {
            return;
        }
        let state = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(REAP_INTERVAL);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                if state.is_shutting_down() {
                    return;
                }
                let expired = state.reap_expired().await;
                if !expired.is_empty() {
                    state.release_models(expired);
                }
            }
        });
    }

    /// One reaper pass: the models idle past their keep-alive, out of the registry.
    async fn reap_expired(&self) -> Vec<ServingModel> {
        let now = Instant::now();
        let mut g = self.inner.write().await;
        let default_ka = g.keep_alive;
        let mut expired = Vec::new();
        let ids: Vec<String> = g.models.keys().cloned().collect();
        for id in ids {
            // A request holds the model's `ServingModel` (resolved, not yet admitted) or
            // its permit (admitted, generating / streaming): both hold `pending`.
            let busy = Arc::strong_count(&g.models[&id].pending) > 1;
            let life = g.life.entry(id.clone()).or_insert(ModelLife {
                keep_alive: default_ka,
                idle_since: now,
            });
            if busy {
                life.idle_since = now;
                continue;
            }
            if let KeepAlive::For(d) = life.keep_alive {
                if now.duration_since(life.idle_since) >= d {
                    expired.push(id);
                }
            }
        }
        let mut out = Vec::with_capacity(expired.len());
        for id in expired {
            g.life.remove(&id);
            if let Some(sm) = g.models.remove(&id) {
                tracing::info!(model = %id, "keep_alive expired: model unloaded");
                out.push(sm);
            }
        }
        out
    }

    /// Unloaded models (already out of the registry): drop them off the async threads,
    /// wait for their last requests, then give their memory back
    /// ([`Self::reclaim_device_memory`]).
    pub(crate) fn release_models(&self, models: Vec<ServingModel>) {
        if models.is_empty() {
            return;
        }
        let state = self.clone();
        tokio::spawn(async move {
            let mut holders = Vec::with_capacity(models.len());
            for sm in models {
                holders.push((
                    sm.model_id.clone(),
                    sm.pending.clone(),
                    Arc::downgrade(&sm.engine),
                ));
                // The last holder pays the teardown (unmap, KV persist): not on an async
                // worker.
                let _ = tokio::task::spawn_blocking(move || drop(sm)).await;
            }
            let start = Instant::now();
            for (id, pending, engine) in holders {
                while Arc::strong_count(&pending) > 1 || engine.strong_count() > 0 {
                    if start.elapsed() > RELEASE_WAIT_MAX {
                        tracing::warn!(
                            model = %id,
                            "unloaded model still in use after {}s; reclaiming memory anyway",
                            RELEASE_WAIT_MAX.as_secs()
                        );
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
            state.reclaim_device_memory().await;
        });
    }

    /// Give back what unloaded models left behind: the tensor-dedup table's dead
    /// entries, their device weight copies (and with nothing loaded, the K/V mirrors and
    /// scratch too — [`rustllama_models::accel::release_device_memory`]), and the heap
    /// pages. The models still loaded upload their weights again on their next request;
    /// their requests are held off while their weights are freed (every permit of each
    /// contiguous-engine model; a fused-decode model's driver is not gated here). Runs
    /// one at a time with loads: a load re-arms device state this would reset.
    pub(crate) async fn reclaim_device_memory(&self) {
        let _one_load = self.load_lock.clone().lock_owned().await;
        let others: Vec<ServingModel> = self.inner.read().await.models.values().cloned().collect();
        let others_loaded = !others.is_empty();
        let mut permits = Vec::new();
        for sm in &others {
            if sm.cpu_engine.is_some() {
                if let Ok(p) = sm
                    .gate
                    .clone()
                    .acquire_many_owned(sm.concurrency() as u32)
                    .await
                {
                    permits.push(p);
                }
            }
        }
        drop(others);
        let _ = tokio::task::spawn_blocking(move || {
            rustllama_engine::dedup_sweep();
            rustllama_models::accel::release_device_memory(others_loaded);
            rustllama_engine::trim_host_heap();
        })
        .await;
        drop(permits);
    }
}

/// Run `loader` on a blocking-pool thread (its future need not be `Send`; the load
/// blocks). `unconstrained`: tokio's cooperative budget would otherwise make a long
/// load's inner awaits on this one thread busy-spin.
async fn run_loader(loader: ModelLoader, req: ModelLoadRequest) -> Result<ServingModel, String> {
    let handle = tokio::runtime::Handle::current();
    tokio::task::spawn_blocking(move || handle.block_on(tokio::task::unconstrained(loader(req))))
        .await
        .map_err(|e| format!("model load panicked: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_alive_from_json_takes_numbers_and_durations() {
        use serde_json::json;
        let d = |s: f64| Some(KeepAlive::For(Duration::from_secs_f64(s)));
        assert_eq!(keep_alive_from_json(Some(&json!(0))), d(0.0));
        assert_eq!(keep_alive_from_json(Some(&json!(300))), d(300.0));
        assert_eq!(
            keep_alive_from_json(Some(&json!(-1))),
            Some(KeepAlive::Forever)
        );
        assert_eq!(keep_alive_from_json(Some(&json!("10m"))), d(600.0));
        assert_eq!(
            keep_alive_from_json(Some(&json!("-1"))),
            Some(KeepAlive::Forever)
        );
        assert_eq!(keep_alive_from_json(Some(&json!("soon"))), None);
        assert_eq!(keep_alive_from_json(Some(&json!(null))), None);
        assert_eq!(keep_alive_from_json(None), None);
    }
}
