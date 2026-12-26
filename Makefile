CC = gcc
CFLAGS ?= -O2 -Wall -Wextra
CPPFLAGS += -Iinclude
LDLIBS += -lm

ifeq ($(OS),Windows_NT)
EXE := .exe
endif
APP := test/app$(EXE)
SOURCES := $(wildcard source/*.c)
HEADERS := $(wildcard include/*.h)

.PHONY: all run verify tile tiles tiles-detail clean help
all: $(APP)

$(APP): test/main.c $(SOURCES) $(HEADERS) Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 test/main.c $(SOURCES) $(LDFLAGS) $(LDLIBS) -o $@

run: all
	./$(APP)

verify: all
	./$(APP) --verify

T ?= 1
K ?= 4
D ?= 128
MODE ?= reuse
tile: all
	./$(APP) --tile $(T) $(K) $(D) $(MODE)

tiles: all
	./$(APP) --tiles

tiles-detail: all
	./$(APP) --tiles-detail

clean:
ifeq ($(OS),Windows_NT)
	if exist test\app.exe del /Q test\app.exe
else
	rm -f test/app
endif

help:
	@echo all     Build the application
	@echo run     Process layer 00 and write data/out_y.txt
	@echo verify  Compare all five layers against local golden files
	@echo tile    Profile and verify e.g. make tile T=1 K=4 D=128
	@echo tiles   Compare configurations in a compact table
	@echo tiles-detail  Show all counters and per-layer results
	@echo clean   Remove compiled binary
