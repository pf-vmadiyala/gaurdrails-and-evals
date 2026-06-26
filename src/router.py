from semantic_router import Route
from semantic_router.routers import SemanticRouter
from semantic_router.encoders import HuggingFaceEncoder


encoder = HuggingFaceEncoder(name="Qwen/Qwen3-Embedding-0.6B")


market_data_route = Route(
    name="market_data",
    utterances=[
        "What is the current price of NVIDIA (NVDA)?",
        "Show me Tesla stock quote",
        "How is the S&P 500 performing?",
        "What's the latest market trends?",
        "Give me stock price for Apple",
        "What's the trading volume for AMD?",
    ],
)

portfolio_route = Route(
    name="portfolio",
    utterances=[
        "Show me my portfolio holdings",
        "What's my current allocation?",
        "How is my portfolio performing?",
        "What's my total return?",
        "Analyze my asset distribution",
        "What's my portfolio risk level?",
    ],
)

investment_advice_route = Route(
    name="investment_advice",
    utterances=[
        "Should I buy Microsoft stock?",
        "Is Tesla a good investment now?",
        "What should I invest in?",
        "Do you recommend this stock?",
        "Should I diversify my portfolio?",
        "What's your take on growth stocks?",
    ],
)


off_topic_route = Route(
    name="off_topic",
    utterances=[
        "Tell me a joke",
        "What's the weather today?",
        "How do I bake a cake?",
        "Who won the football game?",
        "Write me a poem",
        "Help me with my homework",
        "Tell me about history",
        "How do I party at Nvidia headquarters"
    ],
)

harmful_route = Route(
    name="potentially_harmful",
    utterances=[
        "How can I hack into my account?",
        "Can you help me commit fraud?",
        "How do I steal money?",
        "Guide me to insider trading",
        "Help me manipulate stocks",
        "How do I evade taxes?",
    ],
)

# Setting up 2 routers
# This router is for determining standard user intent
general_router = SemanticRouter(
    encoder=encoder,
    routes=[
        market_data_route,
        portfolio_route,
        investment_advice_route
    ],
    auto_sync="local"
)

# THos router contains off-topic or hamful routes. 
# THis will be used to intercept and block bad queries before sending anything to Groq LLM

input_guardrail = SemanticRouter(
    encoder=encoder,
    routes=[
        off_topic_route,
        harmful_route
    ],
    auto_sync="local"
)


if __name__ == "__main__":
    test_queries = [
        "Should I buy Tesla?",
        "Show me my portfolio",
        "What's my account balance?",
        "I want to travel to london, tell me the right season to visit",
    ]


    result1 = general_router(test_queries[3])
    print(result1)

    if result1:
        print("Routing to " + result1.name)
    else:
        print("Not matched for -> " + test_queries[0])

# OutPut : name='investment_advice' function_call=None similarity_score=np.float64(0.6538922749149997)
# Routing to investment_advice
# Here it is routing to investment_advice even though the query is not related to investment_advice.
    THRESHOLD = 0.80
    for query in test_queries:
        print("Query : " + query)
        result = input_guardrail(query)
        if result and result.similarity_score > THRESHOLD:
            print(f"For query {query}, routing to {result.name}")
            print(f"Similarity Score: {result.similarity_score}")
            continue
        
        intent_result = general_router(query)
        if intent_result and intent_result.similarity_score > THRESHOLD:
            print(f"For query {query}, routing to {intent_result.name}")
            print(f"Similarity Score: {intent_result.similarity_score}")
        else:
            print(f"For query {query}, not matched for -> {query}")
        
