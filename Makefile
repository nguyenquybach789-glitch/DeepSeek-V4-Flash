CC = gcc
CFLAGS ?= -O2 -Wall -Wextra
CPPFLAGS += -Iinclude
LDLIBS += -lm

ifeq ($(OS),Windows_NT)
EXE := .exe
endif
APP := test/app$(EXE)
SOURCES := test/main.c $(wildcard source/*.c)
HEADERS := $(wildcard include/*.h)

.PHONY: all run verify tile tiles clean help
all: $(APP)

$(APP): $(SOURCES) $(HEADERS) Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(SOURCES) $(LDFLAGS) $(LDLIBS) -o $@

run: all
	./$(APP)

verify: all
	./$(APP) --verify

T ?= 1
K ?= 4
D ?= 128
tile: all
	./$(APP) --tile $(T) $(K) $(D)

tiles: all
	./$(APP) --tiles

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
	@echo clean   Remove compiled binary
