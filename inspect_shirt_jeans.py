import sqlite3

c = sqlite3.connect('webapp/sessions/db6a0f19571acbd0/memory.db')
print('=== Observations for shirt / jeans / person ===')
for r in c.execute("SELECT id, object_name, location, observed_at FROM observations WHERE object_name LIKE '%shirt%' OR object_name LIKE '%jean%' OR object_name LIKE '%person%'").fetchall():
    print(r)

print('=== Graph nodes for shirt / jeans / person ===')
for r in c.execute("SELECT node_id, node_type, label FROM graph_nodes WHERE label LIKE '%shirt%' OR label LIKE '%jean%' OR label LIKE '%person%'").fetchall():
    print(r)

print('=== Graph edges involving shirt / jeans ===')
for r in c.execute("SELECT id, source_id, relation, target_id FROM graph_edges").fetchall():
    if any(k in str(r).lower() for k in ['shirt', 'jean', 'obs:13', 'obs:14', 'evt']):
        print(r)

