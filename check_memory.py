
import sqlite3

conn = sqlite3.connect("spatial_memory.db")

rows = conn.execute("""
    SELECT id, object_name, location, observed_at
    FROM observations
    ORDER BY id DESC
""").fetchall()

for row in rows:
    print(row)

conn.close()
