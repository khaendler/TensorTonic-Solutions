def advance_agent_state(state: dict, step: dict, observation) -> dict:
    """
    Returns a new state dictionary with updated scratchpad and trajectory.
    """
    out = state.copy()
    out["status"] = state.get("status", "running")
    out["scratchpad"] = state.get("scratchpad", "")
    out["trajectory"] = list(state.get("trajectory", []))
    out["final_answer"] = state.get("final_answer")

    final_answer = step.get("final_answer")
    thought = step.get("thought") or ""
    if final_answer is not None:
        out["status"] = "completed"
        out["final_answer"] = final_answer
        out["scratchpad"] += f"Thought: {thought}\nFinal Answer: {final_answer}"
        return out

    action = step["action"]
    action_input = step["action_input"]
    out["trajectory"].append({"action": action, "action_input": action_input, "observation": observation})
    out["scratchpad"] += f"Thought: {thought}\nAction: {action}\nAction Input: {action_input}\nObservation: {observation}\n"
    return out