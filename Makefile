# Compiler
CC = gcc

# Directories
INC_DIR = include
SRC_DIR = src
OBJ_DIR = obj

# -I include  tells gcc "also look here for headers" -- this is the
# actual fix for the "parser.h: No such file or directory" error.
CFLAGS = -Wall -Wextra -O2 -std=c11 -I$(INC_DIR)

# Executable name
TARGET = ivsa_pipeline

# Headers -- listed once here so every .o below can depend on all of
# them. Slightly conservative (not every .c includes every header),
# but it means editing any header always triggers a full rebuild
# instead of leaving a stale .o around.
HEADERS = $(INC_DIR)/session.h $(INC_DIR)/parser.h $(INC_DIR)/dataset.h

# main.c lives at the repo root; parser.c and dataset.c live in src/
OBJECTS = $(OBJ_DIR)/main.o $(OBJ_DIR)/parser.o $(OBJ_DIR)/dataset.o


# Default target
all: $(TARGET)


# Link object files into the executable
$(TARGET): $(OBJECTS)
	$(CC) $(CFLAGS) $(OBJECTS) -o $(TARGET)


# Rule for main.c specifically, since it's at the repo root (not in src/)
$(OBJ_DIR)/main.o: main.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c main.c -o $@

# Pattern rule for everything else, which lives in src/
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(HEADERS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

# Create obj/ automatically if it doesn't exist yet.
# The "|" above means this is an order-only prerequisite: make sure
# obj/ exists before compiling, but don't recompile everything just
# because obj/'s timestamp changed.
$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)


# Remove compiled files
clean:
	rm -f $(OBJ_DIR)/*.o $(TARGET)

.PHONY: all clean
