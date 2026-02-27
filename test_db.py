"""
Temporary script to inspect the chat_history.db and diagnose session issues.

Run:  python test_db.py
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "chat_history.db")

print(f"📂 Database path: {DB_PATH}")
print(f"📏 Database size: {os.path.getsize(DB_PATH) / 1024:.1f} KB")
print()

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# 1. List all tables
tables = cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()
print(f"📋 Tables found: {[t[0] for t in tables]}")
print()

# 2. For each table, show schema and row count
for (table_name,) in tables:
    print(f"{'='*60}")
    print(f"📊 Table: {table_name}")
    print(f"{'='*60}")

    # Schema
    cols = cursor.execute(f"PRAGMA table_info({table_name})").fetchall()
    print("  Columns:")
    for col in cols:
        print(f"    - {col[1]} ({col[2]})")

    # Row count
    count = cursor.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"  Row count: {count}")

    # Sample rows
    if count > 0:
        rows = cursor.execute(f"SELECT * FROM {table_name} LIMIT 5").fetchall()
        print(f"  Sample rows (first 5):")
        for row in rows:
            # Truncate long values for readability
            display = []
            for val in row:
                s = str(val)
                if len(s) > 80:
                    s = s[:80] + "..."
                display.append(s)
            print(f"    {display}")
    print()

# 3. Try to extract unique thread_ids (session IDs)
print(f"{'='*60}")
print("🔑 Unique thread_ids (sessions) in the database:")
print(f"{'='*60}")

for (table_name,) in tables:
    col_names = [col[1] for col in cursor.execute(f"PRAGMA table_info({table_name})").fetchall()]
    if "thread_id" in col_names:
        thread_ids = cursor.execute(
            f"SELECT DISTINCT thread_id FROM {table_name}"
        ).fetchall()
        print(f"\n  From table '{table_name}':")
        for (tid,) in thread_ids:
            msg_count = cursor.execute(
                f"SELECT COUNT(*) FROM {table_name} WHERE thread_id = ?", (tid,)
            ).fetchone()[0]
            print(f"    📌 {tid}  ({msg_count} rows)")

conn.close()

print("\n✅ Done! Copy and paste the output above so we can fix the issue.")
