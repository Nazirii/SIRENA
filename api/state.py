"""
State yang dishare antara pipeline (jalan di thread biasa) dan API (async).
Ini yang bikin dua dunia berbeda (sync pipeline vs async FastAPI) bisa saling
komunikasi tanpa restrukturisasi besar.
"""

main_loop = None       # asyncio event loop FastAPI, diisi saat startup
clip_buffer = None     # instance ClipBuffer, diisi saat pipeline mulai jalan
pending_events = {}    # event_id -> {cctv_id, type, timestamp, temp_clip_path}
