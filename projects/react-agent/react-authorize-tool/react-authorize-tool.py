def authorize_tool_call(tool_name: str, arguments: dict, policies: dict, approved: bool) -> dict:
    """
    Returns allowed, reason, and a missing-key list in a dictionary.
    """
    if tool_name not in policies:
        return {"allowed": False, "reason": "unknown_tool", "missing": []}
    policy = policies[tool_name]
    missing = [arg for arg in policy.get("required_fields", []) if arg not in arguments]
    if missing:
        return {"allowed": False, "reason": "missing_arguments", "missing": missing}
    if policy.get("requires_approval", False) and not approved:
        return {"allowed": False, "reason": "approval_required", "missing": []}
    return {"allowed": True, "reason": "allowed", "missing": []}