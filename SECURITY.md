# Security

## API keys

The LLM agent needs a Groq API key. It is read from the `GROQ_API_KEY` environment variable. Do not paste a key into a source file, and do not commit `.env`.

An earlier version of this code kept a key in `main_agent.py` and `run_trial.py`. Those lines now read the environment instead. **If a key was ever committed or shared, treat it as exposed and rotate it in the Groq console.** Removing it from the latest commit does not remove it from git history.

## Reporting a problem

Open a GitHub issue for ordinary bugs. For anything that involves a leaked credential, contact the corresponding author directly instead of posting details in a public issue.
