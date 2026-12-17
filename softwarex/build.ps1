# Build the SoftwareX paper via Docker Compose: main.tex -> build/main.pdf
Push-Location $PSScriptRoot
try { docker compose run --rm latex } finally { Pop-Location }
