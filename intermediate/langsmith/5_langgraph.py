# pip install -U langgraph langchain-openai pydantic python-dotenv langsmith

import operator
from typing import TypedDict, Annotated, List
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langsmith import traceable
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

# ---------- Setup ----------
os.environ["LANGCHAIN_PROJECT"]="first langgraph observe"
load_dotenv()
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="openai/gpt-oss-20b",
    temperature=0.2,
)

# ---------- Structured schema & model ----------
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay")
    score: float = Field(description="Score out of 10", ge=0, le=10)

structured_model = llm.with_structured_output(EvaluationSchema, method="json_schema")

# ---------- Sample essay ----------
essay2 = """# Cricket: A Game of Skill and Passion

Cricket is one of the world's most beloved sports, played across continents and followed by billions of fans. Originating in England in the 16th century, it spread through the British Empire and found especially devoted homes in South Asia, Australia, the Caribbean, and Africa. In countries like Bangladesh, India, and Pakistan, cricket is far more than a game; it is a shared emotion that unites people across class, language, and region.

The sport is played between two teams of eleven players. One side bats, trying to score runs, while the other bowls and fields, trying to dismiss batters and limit scoring. Cricket exists in three main formats: Test matches, which stretch up to five days and test endurance and technique; One Day Internationals, which balance strategy and pace; and Twenty20, a fast, explosive format that has transformed the modern game and given rise to leagues like the IPL and BPL.

What makes cricket special is its blend of individual brilliance and teamwork. A batter's patient innings, a bowler's perfect yorker, or a fielder's stunning catch can change the course of a match. The game also demands mental strength, as players must handle pressure, adapt to conditions, and make quick decisions. Cricket has traditionally been called "the gentleman's game," reflecting values of fair play, respect for opponents, and acceptance of umpires' decisions.

Beyond entertainment, cricket creates heroes and memories that last generations. Moments such as a last-over victory or a record-breaking century become part of national identity. Young players in streets, fields, and alleys dream of wearing their country's jersey, inspired by the legends before them.

In conclusion, cricket endures because it offers drama, discipline, and community. As the game continues to evolve with new technology and formats, its core spirit of competition and sportsmanship remains unchanged, keeping it close to the hearts of millions worldwide.
"""

# ---------- LangGraph state ----------
class ESSAYState(TypedDict, total=False):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[List[int], operator.add]  # merges parallel lists
    avg_score: float

# ---------- Traced node functions ----------
@traceable(name="evaluate_language_fn", tags=["dimension:language"], metadata={"dimension": "language"})
def evaluate_language(state: ESSAYState):
    prompt = (
        "Evaluate the language quality of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )
    out = structured_model.invoke(prompt)
    return {"language_feedback": out.feedback, "individual_scores": [out.score]}

@traceable(name="evaluate_analysis_fn", tags=["dimension:analysis"], metadata={"dimension": "analysis"})
def evaluate_analysis(state: ESSAYState):
    prompt = (
        "Evaluate the depth of analysis of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )
    out = structured_model.invoke(prompt)
    return {"analysis_feedback": out.feedback, "individual_scores": [out.score]}

@traceable(name="evaluate_thought_fn", tags=["dimension:clarity"], metadata={"dimension": "clarity_of_thought"})
def evaluate_thought(state: ESSAYState):
    prompt = (
        "Evaluate the clarity of thought of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )
    out = structured_model.invoke(prompt)
    return {"clarity_feedback": out.feedback, "individual_scores": [out.score]}

@traceable(name="final_evaluation_fn", tags=["aggregate"])
def final_evaluation(state: ESSAYState):
    prompt = (
        "Based on the following feedback, create a summarized overall feedback.\n\n"
        f"Language feedback: {state.get('language_feedback','')}\n"
        f"Depth of analysis feedback: {state.get('analysis_feedback','')}\n"
        f"Clarity of thought feedback: {state.get('clarity_feedback','')}\n"
    )
    overall = llm.invoke(prompt).content
    scores = state.get("individual_scores", []) or []
    avg = (sum(scores) / len(scores)) if scores else 0.0
    return {"overall_feedback": overall, "avg_score": avg}

# ---------- Build graph ----------
graph = StateGraph(ESSAYState)

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)

# Fan-out → join
graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")
graph.add_edge("final_evaluation", END)

workflow = graph.compile()

# ---------- Direct invoke without wrapper ----------
if __name__ == "__main__":
    result = workflow.invoke(
        {"essay": essay2},
        config={
            "run_name": "evaluate_essay",  # becomes root run name
            "tags": ["essay", "langgraph", "evaluation"],
            "metadata": {
                "essay_length": len(essay2),
                "model": "openai/gpt-oss-20b",
                "dimensions": ["language", "analysis", "clarity"],
            },
        },
    )

    print("\n=== Evaluation Results ===")
    print("Language feedback:\n", result.get("language_feedback", ""), "\n")
    print("Analysis feedback:\n", result.get("analysis_feedback", ""), "\n")
    print("Clarity feedback:\n", result.get("clarity_feedback", ""), "\n")
    print("Overall feedback:\n", result.get("overall_feedback", ""), "\n")
    print("Individual scores:", result.get("individual_scores", []))
    print("Average score:", result.get("avg_score", 0.0))
