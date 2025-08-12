from query_data import query_rag
from get_embeddings import get_embedding_function
from langchain_community.llms.ollama import Ollama
from langchain.evaluation import EmbeddingDistance
from langchain.evaluation import load_evaluator

EVAL_PROMPT = """
Expected Response: {expected_response}
Actual Response: {actual_response}
---
(Answer with 'true' or 'false') Does the actual response match the expected response?
"""

def test_deadline():
    assert query_and_validate(
        question= " In respect to termination what is deadline ?",
        expected_response= """The Effectiveness Deadline is the date ninety (90) days after the Signature Date 
            """,
    )

def test_component():
    assert query_and_validate(
        question= " what are major components of DEEP Project ?",
        expected_response= """ Component 1: Improving Digital Economy, Governance and Sevice Delivery Capabilites.
        Component 2: Pakistan Business Portal
        Component 3:Project Management
        Component 4: Contigent Emergency Response Component
            """,
    )

def query_and_validate(question: str, expected_response: str):
    response_text = query_rag(question)
    prompt = EVAL_PROMPT.format(
        expected_response=expected_response, actual_response=response_text
    )

    model = Ollama(model="mistral")
    evaluation_results_str = model.invoke(prompt)
    evaluation_results_str_cleaned = evaluation_results_str.strip().lower()

    print(prompt)

    evaluator = load_evaluator("embedding_distance", embeddings=get_embedding_function(), distance_metric=EmbeddingDistance.EUCLIDEAN)

    if "true" in evaluation_results_str_cleaned:
        # Print response in Green if it is correct.
        print("\033[92m" + f"Response: {evaluation_results_str_cleaned}" + "\033[0m")
        return True
    elif "false" in evaluation_results_str_cleaned:
        # get the pairwise distance between the expected result and actual result embeddings
        prob_result = evaluator.evaluate_strings(
            prediction=response_text, reference=expected_response
        )
        if prob_result['score'] >= 0.8:
            print("\033[92m" + f"Response: {evaluation_results_str_cleaned}" + "\033[0m")
            return True
        else:
            # Print response in Red if it is incorrect.
            print("\033[91m" + f"Response: {evaluation_results_str_cleaned}" + "\033[0m")
            return False
    else:
        raise ValueError(
            f"Invalid evaluation result. Cannot determine if 'true' or 'false'."
        )