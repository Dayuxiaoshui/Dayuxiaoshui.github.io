# Dayuxiaoshui.github.io

Personal website & technical blog of **Yuhan Zhou (Dayuxiaoshui)** — [https://dayuxiaoshui.github.io](https://dayuxiaoshui.github.io)

Built with [Hugo](https://gohugo.io/) + [PaperMod](https://github.com/adityatelange/hugo-PaperMod) (Bilingual `中文` / `English`, KaTeX math rendering, full-text search, dark/light mode).

## Writing a New Post

1. Create a Markdown file under `content/zh/posts/<slug>.md` (and optionally `content/en/posts/<slug>.md`):
   ```yaml
   ---
   title: "文章标题"
   date: 2026-12-16T20:00:00+08:00
   slug: "my-new-post"
   tags: ["SGLang", "Mooncake"]
   categories: ["LLM Inference & Transport"]
   math: true
   ShowToc: true
   ---
   ```
2. Push to `main` — GitHub Actions (`.github/workflows/hugo.yaml`) automatically builds and deploys to GitHub Pages.
