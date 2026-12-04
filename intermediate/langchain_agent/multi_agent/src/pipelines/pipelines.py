import re
from src.agents.agents import create_researcher_agent, create_scraper_agent, writer_chain, critic_chain

def run_research_pipeline(topic: str) -> dict:

    state = {}

    # research -> search agent
    print("\n" + "-"*50)
    print("searching agent working .........")
    print("-"*50 + "\n")

    search_agent = create_researcher_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"find recent , reliable , detailed and accurate information about the topic : {topic}")]
    })

    state["search_result"] = search_result["messages"][-1].content
    print("search result : " + "\n" + state["search_result"] + "\n")


    # research -> scraping agent
        # research -> scraping agent
    print("\n" + "-"*50)
    print("scraping agent working .........")
    print("-"*50 + "\n")

    # pull every URL out of the search agent's answer (no duplicates, keep order, max 5)
    urls = list(dict.fromkeys(re.findall(r"https?://[^\s)>\]]+", state["search_result"])))[:5]
    state["urls"] = urls
    print("urls found :", urls, "\n")

    scraping_agent = create_scraper_agent()
    scraped_pages = []

    for url in urls:
        print(f"scraping : {url}")
        try:
            scraping_result = scraping_agent.invoke({
                "messages": [("user", f"Topic: {topic}\nURL: {url}")]
            })
            scraped_pages.append(scraping_result["messages"][-1].content)
        except Exception as e:
            scraped_pages.append(f"**Source:** {url}\n**Notes:** scraping failed ({e})")

    state["scrapped_result"] = "\n\n---\n\n".join(scraped_pages)
    print("scrapped result : " + "\n" + state["scrapped_result"] + "\n")


    # writer chain
    print("\n" + "-"*50)
    print("writer working .........")
    print("-"*50 + "\n")

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": state["scrapped_result"],
    })
    print("report : " + "\n" + state["report"] + "\n")


    # critic chain
    print("\n" + "-"*50)
    print("critic working .........")
    print("-"*50 + "\n")

    state["review"] = critic_chain.invoke({
        "topic": topic,
        "research": state["scrapped_result"],
        "report": state["report"],
    })
    print("review : " + "\n" + state["review"] + "\n")

    return state