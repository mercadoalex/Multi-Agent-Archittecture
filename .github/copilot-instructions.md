<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# Copilot Instructions — Multi-Agent Architectures Article

This workspace contains a technical article about Multi-Agent Architectures.

## Writing Style
- Use **simple, clear language** — avoid unnecessary jargon.
- Always accompany concepts with a **visual diagram (ASCII art)** and a **code example (pseudocode or Python)**.
- Follow the existing structure: Concept → Diagram → Code Example → When to use → Drawback.

## Content Guidelines
- All code examples should be in **Python pseudocode** unless otherwise specified.
- Diagrams should use **ASCII art** for portability.
- Keep examples **realistic and relatable** (software development, research, customer support, etc.).
- When adding new sections, update the **Table of Contents** in `article.md`.

## Terminology
- "Agent" = an autonomous AI component with a brain (LLM), memory, and tools.
- "Orchestrator" = a supervisor agent that delegates to worker agents.
- "Blackboard" = a shared memory store accessible by all agents.
