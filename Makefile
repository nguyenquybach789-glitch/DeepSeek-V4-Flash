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

.PHONY: all run verify clean help
all: $(APP)

$(APP): test/main.c $(SOURCES) $(HEADERS) Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 test/main.c $(SOURCES) $(LDFLAGS) $(LDLIBS) -o $@

run: all
	./$(APP)

verify: all
	./$(APP) --verify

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
	@echo clean   Remove compiled binary
