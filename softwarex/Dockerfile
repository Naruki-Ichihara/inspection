# TeX build environment (the same image, paper-tex, as the other manuscripts)
FROM texlive/texlive:latest

# git: used by VS Code inside a Dev Container
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /work

CMD ["latexmk", "main.tex"]
