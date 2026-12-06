# Build the paper:   make
# Clean temp files:  make clean
# arXiv package:     make arxiv   (creates ../arxiv-submission.tar.gz)

MAIN = main

all:
	latexmk -pdf -interaction=nonstopmode $(MAIN).tex

watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN).tex

clean:
	latexmk -C

arxiv: all
	tar czf ../arxiv-submission.tar.gz $(MAIN).tex $(MAIN).bbl sections figures

.PHONY: all watch clean arxiv
