def evaluate_agent_trajectory(actual_calls: list, expected_calls: list, mode: str, max_steps: int) -> dict:
    """
    Returns a dictionary with boolean pass/budget flags and integer step counts.
    """
    def eq(left, right):
        return left.get("action") == right.get("action") and left.get("action_input") == right.get("action_input")

    matched_steps = 0
    path_matches = False
    
    if mode == "strict":
        num_matched = sum(1 for actual, expected in zip(actual_calls, expected_calls) if eq(actual, expected))
        path_matches = len(actual_calls) == len(expected_calls) and num_matched == len(expected_calls)
    else:
        ptr = 0
        for actual in actual_calls:
            if ptr < len(expected_calls) and eq(actual, expected_calls[ptr]):
                ptr += 1
        num_matched = ptr
        path_matches = num_matched == len(expected_calls)

    within_budget = len(actual_calls) <= max_steps
    return {
        "passed": path_matches and within_budget,
        "matched_steps": num_matched,
        "required_steps": len(expected_calls),
        "extra_steps": max(0, len(actual_calls) - len(expected_calls)),
        "within_budget": within_budget,
    }