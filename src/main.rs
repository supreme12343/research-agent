//! Research Agent: planner -> researcher -> writer pipeline.
//! Deterministic, offline, std-only. The "AI" roles are rule-based
//! stand-ins with the same interfaces a real LLM backend would use.

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::process::ExitCode;

// ---------- Data model ----------

#[derive(Debug, Clone)]
struct Source {
    title: String,
    body: String,
    /// 0.0..=1.0 prior trust (journal > blog > forum, say).
    credibility: f64,
}

#[derive(Debug, Clone)]
struct ScoredSource {
    source: Source,
    relevance: f64, // keyword overlap with topic, 0.0..=1.0
    score: f64,     // blended final score
    matched_terms: Vec<String>,
}

#[derive(Debug)]
struct Brief {
    topic: String,
    sub_questions: Vec<String>,
    ranked: Vec<ScoredSource>,
    coverage: Vec<(String, usize)>, // sub-question -> supporting sources
    gaps: Vec<String>,
}

// ---------- Planner role ----------

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "of", "for", "and", "or", "to", "in", "on", "with", "how", "what", "why",
    "is", "are", "does", "do", "can", "should", "best", "using", "use",
];

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 2 && !STOPWORDS.contains(w))
        .map(|w| w.to_string())
        .collect()
}

fn keywords(topic: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    tokenize(topic)
        .into_iter()
        .filter(|w| seen.insert(w.clone()))
        .collect()
}

/// Decompose a topic into researchable sub-questions. A real planner
/// LLM would tailor these; the templates keep the pipeline shape.
fn plan(topic: &str) -> Vec<String> {
    let kws = keywords(topic);
    let focus = if kws.is_empty() {
        topic.to_string()
    } else {
        kws.join(" ")
    };
    let mut qs = vec![
        format!("What is {topic}, and what problem does it solve?"),
        format!("What evidence exists that {focus} works in practice?"),
        format!("What are the main costs, risks, and failure modes of {focus}?"),
        format!("How does {focus} compare with the leading alternatives?"),
        format!("What would a small first experiment with {focus} look like?"),
    ];
    // One question per extra keyword keeps narrow topics honest.
    for kw in kws.iter().skip(2).take(2) {
        qs.push(format!("How does the '{kw}' aspect affect outcomes for {topic}?"));
    }
    qs
}

// ---------- Researcher role ----------

fn score_source(topic_terms: &[String], source: &Source) -> ScoredSource {
    let body_terms: HashSet<String> = tokenize(&format!("{} {}", source.title, source.body))
        .into_iter()
        .collect();
    let matched: Vec<String> = topic_terms
        .iter()
        .filter(|t| body_terms.contains(*t))
        .cloned()
        .collect();
    let relevance = if topic_terms.is_empty() {
        0.0
    } else {
        matched.len() as f64 / topic_terms.len() as f64
    };
    // Relevance dominates; credibility breaks ties and demotes junk.
    let score = 0.75 * relevance + 0.25 * source.credibility.clamp(0.0, 1.0);
    ScoredSource {
        source: source.clone(),
        relevance,
        score,
        matched_terms: matched,
    }
}

fn research(topic: &str, sources: &[Source]) -> Vec<ScoredSource> {
    let terms = keywords(topic);
    let mut scored: Vec<ScoredSource> =
        sources.iter().map(|s| score_source(&terms, s)).collect();
    scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    scored
}

/// Which sub-questions have at least one reasonably relevant source?
fn coverage(sub_questions: &[String], ranked: &[ScoredSource]) -> Vec<(String, usize)> {
    sub_questions
        .iter()
        .map(|q| {
            let q_terms: HashSet<String> = tokenize(q).into_iter().collect();
            let n = ranked
                .iter()
                .filter(|s| s.relevance > 0.0)
                .filter(|s| {
                    tokenize(&s.source.body)
                        .iter()
                        .any(|t| q_terms.contains(t))
                })
                .count();
            (q.clone(), n)
        })
        .collect()
}

// ---------- Writer role ----------

fn first_sentence(body: &str) -> String {
    match body.find(". ") {
        Some(i) => body[..=i].to_string(),
        None => body.to_string(),
    }
}

fn build_brief(topic: &str, sources: &[Source]) -> Brief {
    let sub_questions = plan(topic);
    let ranked = research(topic, sources);
    let cov = coverage(&sub_questions, &ranked);
    let gaps: Vec<String> = cov
        .iter()
        .filter(|(_, n)| *n == 0)
        .map(|(q, _)| q.clone())
        .collect();
    Brief {
        topic: topic.to_string(),
        sub_questions,
        ranked,
        coverage: cov,
        gaps,
    }
}

fn render(brief: &Brief) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Research brief: {}\n\n", brief.topic));
    out.push_str("## Plan (planner)\n");
    for (i, q) in brief.sub_questions.iter().enumerate() {
        out.push_str(&format!("{}. {}\n", i + 1, q));
    }
    out.push_str("\n## Ranked sources (researcher)\n");
    if brief.ranked.is_empty() {
        out.push_str("No sources available.\n");
    }
    for (i, s) in brief.ranked.iter().enumerate() {
        out.push_str(&format!(
            "{}. [score {:.2} | relevance {:.2} | credibility {:.2}] {}\n   matched: {}\n   {}\n",
            i + 1,
            s.score,
            s.relevance,
            s.source.credibility,
            s.source.title,
            if s.matched_terms.is_empty() {
                "-".to_string()
            } else {
                s.matched_terms.join(", ")
            },
            first_sentence(&s.source.body)
        ));
    }
    out.push_str("\n## Synthesis (writer)\n");
    let usable: Vec<&ScoredSource> = brief.ranked.iter().filter(|s| s.relevance > 0.0).collect();
    if usable.is_empty() {
        out.push_str("No source actually addresses this topic; do not draw conclusions yet.\n");
    } else {
        out.push_str(&format!(
            "{} of {} sources are on-topic. Strongest evidence: \"{}\" (score {:.2}).\n",
            usable.len(),
            brief.ranked.len(),
            usable[0].source.title,
            usable[0].score
        ));
        for s in usable.iter().take(3) {
            out.push_str(&format!("- {}: {}\n", s.source.title, first_sentence(&s.source.body)));
        }
    }
    out.push_str("\n## Coverage & gaps\n");
    for (q, n) in &brief.coverage {
        out.push_str(&format!("- [{n} source(s)] {q}\n"));
    }
    if brief.gaps.is_empty() {
        out.push_str("No uncovered sub-questions.\n");
    } else {
        out.push_str(&format!(
            "GAP: {} sub-question(s) have no supporting source; research those before deciding.\n",
            brief.gaps.len()
        ));
    }
    out
}

// ---------- Built-in sample corpus ----------

fn sample_sources() -> Vec<Source> {
    let mk = |title: &str, body: &str, credibility: f64| Source {
        title: title.to_string(),
        body: body.to_string(),
        credibility,
    };
    vec![
        mk("Local LLM inference on consumer laptops",
           "Running a local llm on a laptop trades speed for privacy and zero api cost. Quantised 7B models run acceptably on 16 GB RAM, but long context slows generation sharply.",
           0.8),
        mk("Agent frameworks compared",
           "Agent frameworks differ mainly in tool calling, memory, and error recovery. Simple deterministic pipelines often beat autonomous agents on reliability and cost.",
           0.7),
        mk("Rust for systems tooling",
           "Rust gives memory safety without a garbage collector, which suits long-running daemons and CLI tools. Compile times and learning curve are the usual costs.",
           0.85),
        mk("Privacy risks of cloud AI assistants",
           "Cloud assistants send prompts and files to remote servers, creating privacy and retention risks. Local inference keeps data on device but limits model quality.",
           0.75),
        mk("A history of sourdough bread",
           "Sourdough starters need regular feeding with flour and water. Temperature controls fermentation speed and flavour.",
           0.6),
        mk("Benchmarking small language models",
           "Small language models score well on classification and extraction but struggle with multi-step reasoning. Evaluation should use task-specific tests, not just public benchmarks.",
           0.9),
    ]
}

/// Parse a notes file: blocks separated by blank lines; first line of a
/// block is the title, the rest is the body. Credibility defaults 0.5.
fn parse_notes(text: &str) -> Vec<Source> {
    text.split("\n\n")
        .filter_map(|block| {
            let mut lines = block.lines().filter(|l| !l.trim().is_empty());
            let title = lines.next()?.trim().to_string();
            let body: Vec<&str> = lines.collect();
            Some(Source {
                title,
                body: body.join(" "),
                credibility: 0.5,
            })
        })
        .collect()
}

fn term_frequency(sources: &[Source]) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    for s in sources {
        for t in tokenize(&s.body) {
            *map.entry(t).or_insert(0) += 1;
        }
    }
    map
}

// ---------- CLI ----------

fn usage() -> &'static str {
    "Usage: research-agent [--file NOTES.txt] <topic words...>\n\
     Example: research-agent local llm privacy laptop"
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut file: Option<String> = None;
    let mut topic_words: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--file" => {
                i += 1;
                match args.get(i) {
                    Some(p) => file = Some(p.clone()),
                    None => {
                        eprintln!("--file needs a path\n{}", usage());
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return ExitCode::SUCCESS;
            }
            w => topic_words.push(w.to_string()),
        }
        i += 1;
    }
    if topic_words.is_empty() {
        eprintln!("{}", usage());
        return ExitCode::FAILURE;
    }
    let topic = topic_words.join(" ");
    let sources = match &file {
        Some(path) => match fs::read_to_string(path) {
            Ok(text) => parse_notes(&text),
            Err(e) => {
                eprintln!("cannot read {path}: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => sample_sources(),
    };
    let brief = build_brief(&topic, &sources);
    print!("{}", render(&brief));
    let tf = term_frequency(&sources);
    let mut top: Vec<(&String, &usize)> = tf.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1));
    println!(
        "\nCorpus keywords: {}",
        top.iter()
            .take(5)
            .map(|(w, n)| format!("{w}({n})"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_decomposes_topic() {
        let qs = plan("local llm privacy");
        assert!(qs.len() >= 5);
        assert!(qs.iter().all(|q| q.contains('?')));
        assert!(qs[0].contains("local llm privacy"));
    }

    #[test]
    fn relevant_source_outranks_irrelevant() {
        let ranked = research("local llm privacy laptop", &sample_sources());
        assert!(ranked[0].relevance > 0.5);
        let bread = ranked.iter().find(|s| s.source.title.contains("sourdough")).unwrap();
        assert_eq!(bread.relevance, 0.0);
        assert!(ranked[0].score > bread.score);
    }

    #[test]
    fn tokenize_drops_stopwords_and_punctuation() {
        assert_eq!(tokenize("How does the LLM, work?"), vec!["llm", "work"]);
    }

    #[test]
    fn parse_notes_splits_blocks() {
        let src = parse_notes("Title one\nBody text here.\n\nTitle two\nMore body.");
        assert_eq!(src.len(), 2);
        assert_eq!(src[1].title, "Title two");
    }
}
