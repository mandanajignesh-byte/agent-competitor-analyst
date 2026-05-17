import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
TIMEOUT = 10

STRENGTH_TERMS = {
    "leader",
    "leading",
    "dominant",
    "growth",
    "popular",
    "launch",
    "released",
    "open-source",
    "developer",
    "research",
    "breakthrough",
    "partnership",
    "enterprise",
    "platform",
}

WEAKNESS_TERMS = {
    "lawsuit",
    "risk",
    "criticism",
    "concern",
    "controversy",
    "competition",
    "delay",
    "cost",
    "expensive",
    "safety",
    "regulation",
    "outage",
}


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def request_json(url: str, *, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
    response = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def github_slug(company: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", company.lower().replace(" ", "-"))


def fetch_wikipedia(company: str) -> Dict[str, Any]:
    try:
        search_data = request_json(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": company,
                "format": "json",
                "srlimit": 5,
            },
            headers={"User-Agent": "agent-competitor-analyst/1.0"},
        )
        rows = search_data.get("query", {}).get("search", [])
        title = rows[0].get("title", company) if rows else company
        summary = clean_text(rows[0].get("snippet", "")) if rows else ""
        url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

        try:
            summary_data = request_json(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
                headers={"User-Agent": "agent-competitor-analyst/1.0"},
            )
            summary = clean_text(summary_data.get("extract")) or summary
            url = summary_data.get("content_urls", {}).get("desktop", {}).get("page", url)
        except Exception:
            pass

        related = []
        for row in rows[1:5]:
            related.append(
                {
                    "title": row.get("title", ""),
                    "snippet": clean_text(row.get("snippet")),
                    "url": f"https://en.wikipedia.org/wiki/{row.get('title', '').replace(' ', '_')}",
                }
            )

        return {
            "name": "Wikipedia",
            "data": {"title": title, "summary": summary, "url": url, "related": related},
            "error": None,
        }
    except Exception as exc:
        return {"name": "Wikipedia", "data": {}, "error": f"{type(exc).__name__}: {exc}"}


def fetch_github(company: str) -> Dict[str, Any]:
    slug = github_slug(company)
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "agent-competitor-analyst/1.0"}
    try:
        org = request_json(f"https://api.github.com/orgs/{slug}", headers=headers)
        repos = request_json(
            f"https://api.github.com/orgs/{slug}/repos",
            params={"sort": "updated", "direction": "desc", "per_page": 10},
            headers=headers,
        )
        repo_rows = []
        languages = {}
        for repo in repos[:10]:
            language = repo.get("language") or "Unspecified"
            languages[language] = languages.get(language, 0) + 1
            repo_rows.append(
                {
                    "name": repo.get("name", ""),
                    "description": clean_text(repo.get("description")),
                    "language": language,
                    "stars": repo.get("stargazers_count", 0),
                    "forks": repo.get("forks_count", 0),
                    "updated": repo.get("updated_at", "")[:10],
                    "url": repo.get("html_url", ""),
                }
            )
        return {
            "name": "GitHub",
            "data": {
                "login": org.get("login", slug),
                "name": org.get("name") or org.get("login", slug),
                "description": clean_text(org.get("description")),
                "public_repos": org.get("public_repos"),
                "followers": org.get("followers"),
                "url": org.get("html_url"),
                "repos": repo_rows,
                "languages": languages,
            },
            "error": None,
        }
    except Exception as exc:
        return {"name": "GitHub", "data": {}, "error": f"{type(exc).__name__}: {exc}"}


def fetch_hackernews(company: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": company, "tags": "story", "hitsPerPage": 15},
        )
        mentions = []
        for hit in data.get("hits", [])[:15]:
            title = clean_text(hit.get("title") or hit.get("story_title") or "Untitled Hacker News story")
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            mentions.append(
                {
                    "title": title,
                    "url": url,
                    "points": hit.get("points", 0) or 0,
                    "comments": hit.get("num_comments", 0) or 0,
                    "date": hit.get("created_at", "")[:10],
                }
            )
        return {"name": "Hacker News", "data": {"mentions": mentions}, "error": None}
    except Exception as exc:
        return {"name": "Hacker News", "data": {}, "error": f"{type(exc).__name__}: {exc}"}


def fetch_all(company: str) -> Dict[str, Dict[str, Any]]:
    fetchers = [fetch_wikipedia, fetch_github, fetch_hackernews]
    results = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fetcher, company) for fetcher in fetchers]
        for future in as_completed(futures):
            result = future.result()
            results[result["name"]] = result
    return results


def groq_strategy(company: str, results: Dict[str, Dict[str, Any]], failures: List[str]) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None

    wiki = results.get("Wikipedia", {}).get("data", {})
    github = results.get("GitHub", {}).get("data", {})
    hn = results.get("Hacker News", {}).get("data", {})
    prompt = f"""
Company: {company}

Wikipedia company and related context:
{wiki}

GitHub organization and repository footprint:
{github}

Recent Hacker News mentions:
{hn}

Failures:
{failures or "None"}

Write a competitive positioning analysis in a SWOT style. Focus on strengths,
weaknesses, opportunities, threats, market position versus competitors, and
who could beat the company and how. Use only the supplied data; where competitor
details are not directly present, state that the inference is limited.

Required headings exactly:
Strengths
Weaknesses
Opportunities
Threats
Competitive Position
Who beats them and how
"""
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a competitive strategist. Be direct, factual, and careful about unsupported claims.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 1500,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        failures.append(f"Groq API failed: {type(exc).__name__}: {exc}")
        return None


def compact(text: str, limit: int = 180) -> str:
    text = clean_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def fallback_strategy(company: str, results: Dict[str, Dict[str, Any]], failures: List[str]) -> str:
    wiki = results.get("Wikipedia", {}).get("data", {})
    github = results.get("GitHub", {}).get("data", {})
    hn = results.get("Hacker News", {}).get("data", {})
    repos = github.get("repos", [])
    mentions = hn.get("mentions", [])
    languages = github.get("languages", {})

    repo_text = "No public GitHub repository data retrieved."
    if repos:
        top_repo = max(repos, key=lambda repo: repo.get("stars", 0))
        repo_text = f"{top_repo['name']} is the most visible retrieved repo with {top_repo['stars']} stars."

    strength_mentions = [
        mention for mention in mentions if any(term in mention["title"].lower() for term in STRENGTH_TERMS)
    ]
    weakness_mentions = [
        mention for mention in mentions if any(term in mention["title"].lower() for term in WEAKNESS_TERMS)
    ]

    lines = ["Strengths"]
    if wiki.get("summary"):
        lines.append(f"- Recognized identity and category position: {compact(wiki['summary'])}")
    if github:
        lines.append(f"- Public developer footprint: {github.get('public_repos', 'unknown')} repos and {github.get('followers', 'unknown')} GitHub followers.")
    lines.append(f"- Technical visibility: {repo_text}")
    if strength_mentions:
        lines.extend(f"- Recent positive/strategic signal: {item['title']} ({item['date']})." for item in strength_mentions[:2])

    lines.extend(["", "Weaknesses"])
    if weakness_mentions:
        lines.extend(f"- Recent risk signal: {item['title']} ({item['date']})." for item in weakness_mentions[:3])
    else:
        lines.append("- No explicit weakness signal was retrieved from recent Hacker News titles.")
    lines.append("- Exact financial, headcount, customer, and competitor benchmark data are not available from the queried APIs.")

    lines.extend(["", "Opportunities"])
    if repos:
        language_text = ", ".join(f"{name} ({count})" for name, count in sorted(languages.items()))
        lines.append(f"- Expand developer adoption around visible public repositories and language footprint: {language_text}.")
    lines.append("- Use brand visibility and recent discussion to reinforce enterprise, developer, and ecosystem positioning.")

    lines.extend(["", "Threats"])
    related = wiki.get("related", [])
    if related:
        lines.append("- Adjacent Wikipedia search results suggest competing or substitute context:")
        lines.extend(f"- {item['title']}: {compact(item['snippet'], 120)}" for item in related[:3])
    else:
        lines.append("- Direct competitor information was not retrieved, so threat analysis is limited.")
    if weakness_mentions:
        lines.append("- Negative public discussion could shape market perception if it persists.")

    lines.extend(["", "Competitive Position"])
    lines.append(
        f"- {company} appears competitively positioned through public recognition, technical footprint, and recent developer/news visibility, "
        "but this assessment is limited to Wikipedia, GitHub org data, and Hacker News mentions."
    )

    lines.extend(["", "Who beats them and how"])
    lines.append(
        "- A competitor beats them by outperforming on product reliability, distribution, pricing, regulatory trust, developer ecosystem, "
        "or open technical adoption. The queried data does not provide enough direct competitor metrics to name a definitive winner."
    )

    if failures:
        lines.append("")
        lines.extend(f"- {failure}" for failure in failures)

    return "\n".join(lines)


def main() -> None:
    configure_stdout()
    company = os.environ.get("TASK", "").strip()
    if not company:
        print(
            "Strengths\n"
            "- No TASK environment variable was provided.\n\n"
            "Weaknesses\n"
            "- No company was analyzed.\n\n"
            "Opportunities\n"
            "- Set TASK to a company name and rerun the agent.\n\n"
            "Threats\n"
            "- No threat analysis was run.\n\n"
            "Competitive Position\n"
            "- Unknown.\n\n"
            "Who beats them and how\n"
            "- Unknown without a company name."
        )
        return

    results = fetch_all(company)
    failures = [f"{name} failed: {result['error']}" for name, result in results.items() if result.get("error")]
    report = groq_strategy(company, results, failures) or fallback_strategy(company, results, failures)
    print(report)


if __name__ == "__main__":
    main()
