import sqlite3

def get_user_email(username):
    conn = sqlite3.connect("demo.db")
    cursor = conn.cursor()
    # Intentional SQL injection & missing None check
    query = "SELECT email FROM users WHERE username = '" + username + "'"
    cursor.execute(query)
    row = cursor.fetchone()
    return row[0]
