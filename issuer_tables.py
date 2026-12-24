from IPython.display import HTML, display


def issuer_tables(tables, expanded_ticker, escape=True):
    sections = []
    for ticker, table in tables.items():
        opened = " open" if ticker == expanded_ticker else ""
        html = table.to_html(index=False, border=0, na_rep="—", classes="credit-table", escape=escape)
        sections.append(f"<details{opened}><summary>{ticker}</summary><div class='credit-scroll'>{html}</div></details>")
    display(HTML("""
    <style>
    .credit-scroll {overflow-x: auto; margin: .4rem 0 1rem}
    table.credit-table {margin: 0}
    .credit-table th, .credit-table td {padding: .28rem .6rem; white-space: nowrap}
    .credit-table th {text-align: left; border-bottom: 1px solid #7d8693}
    .credit-table small {display: block; opacity: .8; font-size: .83em}
    details > summary {cursor: pointer}
    </style>
    """ + "\n".join(sections)))
