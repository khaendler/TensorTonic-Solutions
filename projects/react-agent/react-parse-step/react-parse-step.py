def parse_react_step(text: str) -> dict:
    """
    Returns thought, action, action_input, and final_answer in a dictionary.
    """
    values = {"thought": None, "action": None, "action_input": None, "final_answer": None}
    labels = [("Thought:", "thought"), ("Action:", "action"), ("Action Input:", "action_input"), ("Final Answer:", "final_answer")]
    
    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
        for label, v_key in labels:
            if line.startswith(label) and values[v_key] is None:
                values[v_key] = line[len(label):].strip()
                break

    return values