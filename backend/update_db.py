import sqlite3
import os

db_path = 'instance/tb_detection.db'
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    try:
        c.execute('ALTER TABLE predictions ADD COLUMN is_approved BOOLEAN DEFAULT 0')
        c.execute('ALTER TABLE predictions ADD COLUMN reviewer_notes TEXT')
        conn.commit()
        print('Schema updated successfully')
    except sqlite3.OperationalError as e:
        if "duplicate column name" in str(e):
            print("Columns already exist")
        else:
            print(f"Error: {e}")
    finally:
        conn.close()
else:
    print("Database not found")
