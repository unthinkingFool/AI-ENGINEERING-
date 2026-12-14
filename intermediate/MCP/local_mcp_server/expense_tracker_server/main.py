from fastmcp import FastMCP
import os
import sqlite3

DB_PATH=os.path.join(os.path.dirname(__file__),"expenses.db")
CATEGORY_PATH=os.path.join(os.path.dirname(__file__),"categories.json")

mcp=FastMCP("ExpenseTracker")

def init_db():
    with sqlite3.connect(DB_PATH) as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS expenses(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT NOT NULL,
                subcategory TEXT DEFAULT '',
                note TEXT DEFAULT ''
            )
        """)

init_db()

# --------------------- MCP TOOLS ----------------------------

@mcp.tool
def add_expense(
    date: str,
    amount: float,
    category: str,
    subcategory: str = "",
    note: str = "",
):
    """
    Add a new expense to the database.
    Date format: YYYY-MM-DD.
    """
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute(
            """
            INSERT INTO expenses (date, amount, category, subcategory, note)
            VALUES (?, ?, ?, ?, ?)
            """,
            (date, amount, category, subcategory, note),
        )
        return {"status": "ok", "id": cur.lastrowid}


@mcp.tool
def list_expenses():
    """
    DISPLAY ALL OUR EXPENSES (the most recent expense at the first)
    """
    with sqlite3.connect(DB_PATH) as c:
        cur=c.execute(
            """
            SELECT id,date,amount,category,subcategory,note FROM expenses ORDER BY date DESC
            """
        )
        cols=[d[0] for d in cur.description]
        return [dict(zip(cols,r)) for r in cur.fetchall()]


@mcp.tool
def list_expenses_among_dates(start_date:str,end_date:str):
    """
    DISPLAY ALL OUR EXPENSES (the most recent expense at the first) in a range of (start_date,end_date)
    """
    with sqlite3.connect(DB_PATH) as c:
        cur=c.execute(
            """
            SELECT id,date,amount,category,subcategory,note FROM expenses WHERE date >=? AND date <=? ORDER BY date DESC
            """,
            (start_date,end_date)
        )
        cols=[d[0] for d in cur.description]
        return [dict(zip(cols,r)) for r in cur.fetchall()]


@mcp.tool
def edit_expense(
    id: int,
    date: str | None = None,
    amount: float | None = None,
    category: str | None = None,
    subcategory: str | None = None,
    note: str | None = None,
):
    """
    Edit an existing expense by id (get the id from list_expenses).
    Only the fields provided are changed. Date format: YYYY-MM-DD.
    """
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute(
            """
            UPDATE expenses
            SET date = COALESCE(?, date),
                amount = COALESCE(?, amount),
                category = COALESCE(?, category),
                subcategory = COALESCE(?, subcategory),
                note = COALESCE(?, note)
            WHERE id = ?
            """,
            (date, amount, category, subcategory, note, id),
        )

        if cur.rowcount == 0:
            return {"status": "error", "message": f"No expense with id {id}"}

        return {"status": "ok", "id": id}

@mcp.tool
def delete_expense(id:int):
    """DELET ANY EXXPENSE"""
    with sqlite3.connect(DB_PATH) as c:
        cur=c.execute(
            """
            DELETE FROM expenses WHERE id=?
            """,
            (id,)
        )

    return {"status":"ok","deleted_rows":cur.rowcount}

# --------------------- end of mcp tools -----------------------------------

# --------------------------------- mcp resources -------------------------
@mcp.resource("expense://categories", mime_type="application/json")
def categories():
    with open(CATEGORY_PATH,"r",encoding="utf-8") as f:
        return f.read()

# ----------------------------- end of mcp resources --------------------

if __name__=="__main__":
    mcp.run()