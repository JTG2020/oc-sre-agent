# Save and install
cp oc-sre-agent /usr/local/bin/oc-sre-agent
chmod +x /usr/local/bin/oc-sre-agent

# Verify oc sees it
oc plugin list | grep sre

# Set your model endpoint
export LLM_BASE_URL="https://gptoss-route.your-cluster.internal/v1"
export LLM_MODEL="gptoss"
export OPENAI_API_KEY="dummy"
export LLM_CA_CERT_PATH="$HOME/.certs/ca-cert.crt"
export LLM_DEBUG_RESPONSE="true"

# Or use OpenAI directly
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="gpt-5.4"
export OPENAI_API_KEY="sk-..."

# Notes:
# - LLM_BASE_URL must be the API root, not .../chat/completions
# - Set LLM_CA_CERT_PATH (or SSL_CERT_FILE) for private/internal CAs
# - Set LLM_DEBUG_RESPONSE=true to print the raw response shape and tool-call info
# - Backward-compatible aliases are also supported:
#   LLM_API_KEY, MAX_TOKENS, MAX_STEPS, SSL_CERT_FILE
# - Sessions are saved in ./sessions by default
# - Override with SESSION_DIR if you want a different location
# - Saved sessions are compact case summaries, not full transcripts
# - New issues automatically reuse similar saved cases and their resolutions


# Describe issue inline — agent takes over immediately
oc sre-agent --cluster prod-ocp --ns payments \
  "payments-api pods are crashlooping since 14:00, not sure why"

# Or blank — it will ask you
oc sre-agent --cluster staging-ocp

# Safe for demos — shows all commands without executing
oc sre-agent --dry-run --cluster prod-ocp \
  "nodes showing memory pressure alerts"
