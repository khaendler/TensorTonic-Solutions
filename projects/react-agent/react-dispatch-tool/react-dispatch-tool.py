def invoke_tool_call(action: str, action_input: str, tools: dict) -> str:
    """
    Returns the tool observation or unknown-tool message as a string.
    """
    return tools[action](action_input) if action in tools else f"Unknown tool: {action}"