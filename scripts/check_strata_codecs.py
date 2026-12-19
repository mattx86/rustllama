import struct

strata_path = '/home/mcs/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata'

with open(strata_path, 'rb') as f:
    # Read header to get section table offset
    magic = f.read(8)
    flags = struct.unpack('<I', f.read(4))[0]
    profile = struct.unpack('<H', f.read(2))[0]
    num_sections = struct.unpack('<H', f.read(2))[0]
    
    # Try 16K layout (table at 0x20)
    f.seek(0x20)
    
    # Read section 3 (expert directory) offset and size
    for i in range(6):
        entry = f.read(64)
        file_offset = struct.unpack('<Q', entry[0:8])[0]
        byte_length = struct.unpack('<Q', entry[8:16])[0]
        section_id = struct.unpack('<I', entry[48:52])[0]
        
        if section_id == 3:
            dir_offset = file_offset
            dir_size = byte_length
            break
    
    # Read expert directory and count codec usage
    f.seek(dir_offset)
    
    gu_codecs = {}  # gate/up codec counts
    dn_codecs = {}  # down codec counts
    
    for i in range(dir_size // 32):
        entry_data = f.read(32)
        expert_id = struct.unpack('<H', entry_data[0:2])[0]
        gu_code = entry_data[2]
        dn_code = entry_data[3]
        
        gu_codecs[gu_code] = gu_codecs.get(gu_code, 0) + 1
        dn_codecs[dn_code] = dn_codecs.get(dn_code, 0) + 1
    
    print("Gate/Up codec usage:")
    for code, count in sorted(gu_codecs.items()):
        print(f"  Codec {code}: {count} experts")
    
    print("\nDown codec usage:")
    for code, count in sorted(dn_codecs.items()):
        print(f"  Codec {code}: {count} experts")