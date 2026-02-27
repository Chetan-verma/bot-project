"""
Quick test to check if the /sessions API endpoint works.

Run while the FastAPI server is running:
    python test_api.py
"""

import requests

API_BASE = "http://localhost:8000"

print("=" * 60)
print("  Testing API Endpoints")
print("=" * 60)

# 1. Health check
print("\n1️⃣  Health check...")
try:
    resp = requests.get(f"{API_BASE}/health")
    print(f"   Status: {resp.status_code}")
    print(f"   Response: {resp.json()}")
except Exception as e:
    print(f"   ❌ FAILED: {e}")
    print("   → Is the API server running? Start it with: python app.py")
    exit(1)

# 2. List sessions
print("\n2️⃣  GET /sessions ...")
try:
    resp = requests.get(f"{API_BASE}/sessions")
    print(f"   Status: {resp.status_code}")
    data = resp.json()
    print(f"   Raw response keys: {list(data.keys())}")
    
    sessions = data.get("sessions", [])
    print(f"   Sessions found: {len(sessions)}")
    
    for i, s in enumerate(sessions):
        print(f"\n   📌 Session {i+1}:")
        print(f"      ID:       {s.get('session_id', 'N/A')}")
        print(f"      Title:    {s.get('title', 'N/A')}")
        print(f"      Messages: {s.get('message_count', 'N/A')}")
        summary = s.get('summary', '')
        if summary:
            print(f"      Summary:  {summary[:80]}...")

except Exception as e:
    print(f"   ❌ FAILED: {e}")
    import traceback
    traceback.print_exc()

# 3. Also test direct DB query
print("\n\n3️⃣  Direct database check...")
try:
    from database.sql_lit import get_all_session_ids
    ids = get_all_session_ids()
    print(f"   Sessions in DB: {len(ids)}")
    for sid in ids:
        print(f"      📌 {sid}")
except Exception as e:
    print(f"   ❌ FAILED: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("  Done!")
print("=" * 60)
