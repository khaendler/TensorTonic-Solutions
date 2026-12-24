def validate_records(records: list, schema: list) -> list:
    """
    Returns a list of result dictionaries.
    """
    checks = {"int": lambda value: type(value) is int, "float": lambda value: type(value) in (int, float), "str": lambda value: type(value) is str}
    
    out = []
    for i, record in enumerate(records):
        errors = []
        for field in schema:
            col = field["column"]
            if col not in record:
                errors.append(f"{col}: missing")
                continue
            val = record[col]
            if val is None:
                if not field["nullable"]:
                    errors.append(f"{col}: null")
                continue
            if not checks[field["type"]](val):
                errors.append(f"{col}: expected {field['type']}, got {type(val).__name__}")
                continue
            if ("min" in field and val < field["min"]) or ("max" in field and val > field["max"]):
                errors.append(f"{col}: out of range")
                
        out.append({"record_index": i, "is_valid": not errors, "errors": errors})
    
    return out
                