def assert_equal_spend(by_reader, candidate):
    """Compare the 24 actual receipts per reader, scenario and capacity as integers."""
    for group in by_reader:
        for offset in (0,1):
            same_capacity = group[offset::2]
            def total(method):
                labels = [r["labels"] for rec in same_capacity for r in rec["arms"][method]["rows"]]
                if len(labels)!=24 or any(type(n) is not int for n in labels):
                    raise ValueError("incomplete or noninteger budget ledger")
                return sum(labels)
            if total(candidate)!=total("yoked"):
                raise ValueError("unequal number of purchased labels")
