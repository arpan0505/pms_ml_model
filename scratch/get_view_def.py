import psycopg2
import sys
import os

sys.path.append(os.path.join(os.getcwd(), "backend"))
from src.db import DB_CONFIG

def get_view_def():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        target = 'pavement_conditon_with_avg_iri'
        cur.execute("SELECT view_definition FROM information_schema.views WHERE table_name = %s", (target,))
        res = cur.fetchone()
        if res:
            print(f"--- View Definition for {target} ---")
            print(res[0])
        else:
            print(f"View {target} not found in information_schema.views (might be a table?)")
            cur.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = %s", (target,))
            if cur.fetchone()[0] > 0:
                print(f"{target} is a TABLE.")
                
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    get_view_def()
