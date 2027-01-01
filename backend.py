from __future__ import annotations

import operator
import os
import re
from pathlib import Path
from typing import Annotated, List, Literal, Optional, TypedDict

import psycopg
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from psycopg.rows import dict_row
from pydantic import BaseModel, Field


# ============================================================
# 0. Environment
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError("DATABASE_URL is missing from your .env file.")

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from your .env file.")

# Tavily is a separate web-search service. It is required only when
# the router decides that web research is needed.
# The Groq key does NOT replace the Tavily key.


# ============================================================
# 1. Pydantic schemas
# ============================================================

class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(
        ...,
        description=(
            "One sentence describing what the reader should be able "
            "to do or understand after this section."
        ),
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3-6 concrete, non-overlapping subpoints for this section.",
    )
    target_words: int = Field(
        ...,
        ge=120,
        le=550,
        description="Target word count for this section (120-550).",
    )
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal[
        "explainer",
        "tutorial",
        "news_roundup",
        "comparison",
        "system_design",
    ] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="For example: [[IMAGE_1]]")
    filename: str = Field(..., description="Filename under images/, e.g. workflow.png")
    alt: str
    caption: str
    prompt: str = Field(
        ...,
        description="Detailed prompt describing the diagram or image to create.",
    )


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)


# ============================================================
# 2. LangGraph state
# ============================================================

class State(TypedDict, total=False):
    topic: str

    # Router and research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # Parallel workers: each worker returns one (task_id, markdown) pair.
    sections: Annotated[List[tuple[int, str]], operator.add]

    # Reducer and image-planning stage
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    # Final markdown
    final: str


# ============================================================
# 3. Groq LLM
# ============================================================

# You can change the model to another model currently available
# in your Groq account.
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY,
)


# ============================================================
# 4. Router
# ============================================================

ROUTER_SYSTEM = """
You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts.
- hybrid (needs_research=true):
  Mostly evergreen topics that need current examples, tools, models, or releases.
- open_book (needs_research=true):
  Volatile topics such as latest news, weekly roundups, rankings, pricing,
  policies, and regulations.

If needs_research=true:
- Return 3-10 useful and specific search queries.
- Avoid generic queries such as only "AI" or "LLM".
- If the user asks for latest/current information, include that time constraint
  in the queries.
"""


def router_node(state: State) -> dict:
    topic = state["topic"]

    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}"),
        ]
    )

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
    }


def route_next(state: State) -> str:
    return "research" if state.get("needs_research", False) else "orchestrator"


# ============================================================
# 5. Research using Tavily
# ============================================================

def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not TAVILY_API_KEY:
        raise ValueError(
            "TAVILY_API_KEY is missing. Add it to .env to enable web research. "
            "Groq API key cannot be used as a Tavily API key."
        )

    tool = TavilySearchResults(
        max_results=max_results,
        tavily_api_key=TAVILY_API_KEY,
    )
    results = tool.invoke({"query": query})

    normalized: List[dict] = []
    for result in results or []:
        normalized.append(
            {
                "title": result.get("title") or "",
                "url": result.get("url") or "",
                "snippet": result.get("content") or result.get("snippet") or "",
                "published_at": (
                    result.get("published_date") or result.get("published_at")
                ),
                "source": result.get("source"),
            }
        )

    return normalized


RESEARCH_SYSTEM = """
You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty URL.
- Prefer relevant and authoritative sources, such as official documentation,
  company engineering blogs, and reputable publications.
- Keep a publication date only when it is explicitly present.
- Never guess a publication date.
- Keep snippets short.
- Deduplicate by URL.
"""


def research_node(state: State) -> dict:
    queries = state.get("queries", []) or []
    max_results = 6

    raw_results: List[dict] = []

    for query in queries[:10]:
        raw_results.extend(_tavily_search(query, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"Raw search results:\n{raw_results}"),
        ]
    )

    # Deduplicate by URL.
    deduplicated = {}
    for item in pack.evidence:
        if item.url:
            deduplicated[item.url] = item

    return {"evidence": list(deduplicated.values())}


# ============================================================
# 6. Orchestrator: create the blog plan
# ============================================================

ORCH_SYSTEM = """
You are a senior technical writer and developer advocate.
Create an actionable outline for a technical blog post.

Hard requirements:
- Create 5-9 sections (tasks).
- Every task must contain:
  1. A one-sentence goal.
  2. 3-6 concrete, non-overlapping bullets.
  3. A target word count between 120 and 550.

Quality requirements:
- Assume the reader is a developer.
- Use correct technical terminology.
- Include at least two of these across the plan:
  * A minimal code example.
  * Edge cases or failure modes.
  * Performance or cost considerations.
  * Security or privacy considerations, where relevant.
  * Debugging or observability tips.

Grounding:
- closed_book: use evergreen knowledge; do not depend on external evidence.
- hybrid: use evidence for up-to-date examples, tools, and releases.
  Mark sections needing fresh information with requires_research=True
  and requires_citations=True.
- open_book: set blog_kind to news_roundup.
  Focus on events and implications, not tutorials.
  If evidence is insufficient, say so transparently and do not invent claims.

Return output matching the Plan schema.
"""


def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)

    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n\n"
                    "Evidence (use only for fresh claims; may be empty):\n"
                    f"{[item.model_dump() for item in evidence][:16]}"
                )
            ),
        ]
    )

    return {"plan": plan}


# ============================================================
# 7. Fan-out: send each task to a worker
# ============================================================

def fanout(state: State):
    plan = state["plan"]
    if plan is None:
        raise ValueError("The orchestrator did not produce a blog plan.")

    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state.get("mode", "closed_book"),
                "plan": plan.model_dump(),
                "evidence": [
                    item.model_dump()
                    for item in state.get("evidence", [])
                ],
            },
        )
        for task in plan.tasks
    ]


# ============================================================
# 8. Worker: write one blog section
# ============================================================

WORKER_SYSTEM = """
You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided goal.
- Cover every bullet in the given order.
- Stay within 15% of the target word count.
- Output only the section content in Markdown.
- Do not write the overall blog title.
- Start with a level-two Markdown heading.

Scope:
- If blog_kind is news_roundup, do not turn the section into a tutorial.
- Focus on supported events and their implications.

Grounding:
- If mode is open_book, do not introduce a specific event, company, model,
  funding, or policy claim unless supported by the provided evidence.
- For supported external claims, attach a Markdown source link.
- Only use URLs supplied in the evidence.
- If a claim cannot be supported by the supplied evidence, say:
  "Not found in provided sources."
- If requires_citations is true, cite external claims using supplied evidence.
- Evergreen explanations do not need citations unless requested.

Code:
- If requires_code is true, include at least one minimal, correct code snippet.

Style:
- Use short paragraphs and useful bullets.
- Avoid fluff and marketing language.
- Be precise and implementation-oriented.
"""


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [
        EvidenceItem(**item)
        for item in payload.get("evidence", [])
    ]

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {item.title} | {item.url} | "
            f"{item.published_at or 'date unknown'} | {item.snippet or ''}"
            for item in evidence[:20]
        )

    response = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {payload['topic']}\n"
                    f"Mode: {payload.get('mode', 'closed_book')}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"Requires research: {task.requires_research}\n"
                    f"Requires citations: {task.requires_citations}\n"
                    f"Requires code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    "Evidence (use only these URLs when citing):\n"
                    f"{evidence_text}"
                )
            ),
        ]
    )

    section_markdown = response.content.strip()
    return {"sections": [(task.id, section_markdown)]}


# ============================================================
# 9. Reducer: merge sections and plan diagrams
# ============================================================

def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("Cannot merge sections because the plan is missing.")

    ordered_sections = [
        markdown
        for _, markdown in sorted(
            state.get("sections", []),
            key=lambda item: item[0],
        )
    ]

    body = "\n\n".join(ordered_sections).strip()
    merged_markdown = f"# {plan.blog_title}\n\n{body}\n"

    return {"merged_md": merged_markdown}


DECIDE_IMAGES_SYSTEM = """
You are an expert technical editor.
Decide whether technical diagrams would materially improve this blog.

Rules:
- Propose at most 3 diagrams.
- Prefer architecture diagrams, process flows, and technical concept diagrams.
- Avoid decorative images.
- Insert placeholders exactly as [[IMAGE_1]], [[IMAGE_2]], or [[IMAGE_3]].
- If no diagram is needed, return the original Markdown unchanged and images=[].
- Each image prompt must describe a clear, useful technical diagram.
- Return output matching the GlobalImagePlan schema.
"""


def decide_images(state: State) -> dict:
    planner = llm.with_structured_output(GlobalImagePlan)

    plan = state["plan"]
    if plan is None:
        raise ValueError("Cannot plan diagrams because the blog plan is missing.")

    image_plan = planner.invoke(
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    "Add diagram placeholders only where they improve understanding.\n\n"
                    f"{state['merged_md']}"
                )
            ),
        ]
    )

    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [
            image.model_dump()
            for image in image_plan.images
        ],
    }


def generate_and_place_images(state: State) -> dict:
    """
    Groq text models do not generate image bytes.
    Therefore, this Groq-only version keeps useful diagram prompts in the
    Markdown instead of calling Gemini or another image-generation provider.
    """

    plan = state["plan"]
    if plan is None:
        raise ValueError("The blog plan is missing.")

    markdown = (
        state.get("md_with_placeholders")
        or state.get("merged_md", "")
    )
    image_specs = state.get("image_specs", []) or []

    for spec in image_specs:
        placeholder = spec["placeholder"]
        prompt_block = (
            f"> **Diagram suggestion: {spec.get('caption', 'Technical diagram')}**\n>\n"
            f"> **Alt text:** {spec.get('alt', '')}\n>\n"
            f"> **Suggested filename:** `images/{spec.get('filename', 'diagram.png')}`\n>\n"
            f"> **Image prompt:** {spec.get('prompt', '')}\n"
        )
        markdown = markdown.replace(placeholder, prompt_block)

    # Make a safe filename for Windows and other operating systems.
    safe_title = re.sub(r'[<>:"/\\\\|?*]+', "_", plan.blog_title).strip(" .")
    if not safe_title:
        safe_title = "generated_blog"

    output_path = Path(f"{safe_title}.md")
    output_path.write_text(markdown, encoding="utf-8")

    return {"final": markdown}


# ============================================================
# 10. Build reducer subgraph
# ============================================================

reducer_graph = StateGraph(State)

reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node(
    "generate_and_place_images",
    generate_and_place_images,
)

reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)

reducer_subgraph = reducer_graph.compile()


# ============================================================
# 11. Build main graph
# ============================================================

graph = StateGraph(State)

graph.add_node("router", router_node)
graph.add_node("research", research_node)
graph.add_node("orchestrator", orchestrator_node)
graph.add_node("worker", worker_node)
graph.add_node("reducer", reducer_subgraph)

graph.add_edge(START, "router")

graph.add_conditional_edges(
    "router",
    route_next,
    {
        "research": "research",
        "orchestrator": "orchestrator",
    },
)

graph.add_edge("research", "orchestrator")

graph.add_conditional_edges(
    "orchestrator",
    fanout,
    ["worker"],
)

graph.add_edge("worker", "reducer")
graph.add_edge("reducer", END)


# ============================================================
# 12. PostgreSQL checkpointer
# ============================================================

DATABASE_URL = get_database_url()

_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row,
    connect_timeout=30,
)

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

app = graph.compile(checkpointer=checkpointer)


# ============================================================
# 13. Run the blog-writing agent
# ============================================================

def generate_blog(topic: str, thread_id: str = "blog-session-1") -> str:
    """
    Generate a blog and save its LangGraph state in PostgreSQL.

    Use a different thread_id for each separate blog conversation.
    """

    result = app.invoke(
        {"topic": topic},
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
    )

    return result["final"]


if __name__ == "__main__":
    blog_topic = input("Enter your blog topic: ").strip()

    if not blog_topic:
        raise ValueError("Please enter a blog topic.")

    blog = generate_blog(
        topic=blog_topic,
        thread_id="blog-session-1",
    )

    print("\nBlog generated successfully!\n")
    print(blog)
    print("\nThe Markdown blog has also been saved in the current folder.")