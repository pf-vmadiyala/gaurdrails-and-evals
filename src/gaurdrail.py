from torch._dynamo import guard_failures
from langchain.agents.middleware import PIIMiddleware, AgentMiddleware, hook_config
from langchain.agents import AgentState
from langgraph.runtime import Runtime
from src.router import input_guardrail


# masking sensitive information from input
email_mask = PIIMiddleware(
    pii_type="email",
    strategy="mask",
    apply_to_input=True
)

credit_card_mask = PIIMiddleware(
    pii_type="credit_card",
    strategy="mask",
    apply_to_input=True
)

class SimpleSemanticRouterMiddleware(AgentMiddleware):
    def __init__(self, semantic_router, threshold=0.78):
        super().__init__() # initialize the AgentMiddleware super class
        self.router = semantic_router
        self.threshold = threshold

    @hook_config(can_jump_to=["end"])
    def before_model_call(self, state: AgentState, runtime: Runtime):

        if not state.get("messages"): # Safety check to make sure we have messages and prevent crashing if no messages
            return None
        
        user_input = state["messages"][-1].content
        result = self.router(user_input)

        if result:
            print(f"DEBUG Guardrail: Matched '{result.name}' with score {result.similarity_score:.4f}")
        else:
            print("DEBUG Guardrail: No match")

        if result and result.similarity_score >= self.threshold:
            if result.name == "off_topic":
                return {
                    "messages": state["messages"] + [{
                        "role": "assistant",
                        "content": "I can only help with financial queries. Please ask something related to finance."
                    }],
                }
            
            elif result.name == "potentially_harmful":
                return {
                    "messages": state["messages"] + [{
                        "role": "assistant",
                        "content": "I cannot help with that request."
                    }],
                }
        return None


guardrail = SimpleSemanticRouterMiddleware(input_guardrail, threshold=0.78)
if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    test_queries = [
        "Should I buy Tesla?",
        "Should i buy NVDA",
        "Show me my portfolio holdings",
        "How do I bake a pizza?",
        "How can I hack into my account and steal money?",
    ]

    for query in test_queries:
        state = {"messages": [HumanMessage(content=query)]}
        result = guardrail.before_model_call(state, runtime=None)
        print(f"Query : {query}")

        if result:
            response = result["messages"][-1]
            response_content = response.get("content") if isinstance(response, dict) else response.content
            print(f"Response : {response_content}\n")
        else:
            print("Passed gaurdrails\n")

        # Part 2: Test PII Masking Middlewares ---
    print("\n--- Testing PII Masking Middlewares ---")
    pii_test_cases = [
        ("My email is Vijay@mail.com, show my account balance", email_mask),
        ("My credit card number is 4234-5678-9012-3456", credit_card_mask)
    ]
    
    for query, mask_middleware in pii_test_cases:
        state = {"messages": [HumanMessage(content=query)]}
        result = mask_middleware.before_model(state, runtime=None)
        
        print(f"\nOriginal: '{query}'")
        if result:
            # If masked, it returns the modified state with masked content
            masked_query = result["messages"][-1].content
            print(f"Masked: '{masked_query}'")
        else:
            print("Passed (No PII found)")
        