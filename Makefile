# Compiler
CC = gcc

# Compiler flags
CFLAGS = -Wall -Wextra -O2

# Executable name
TARGET = ivsa_parser

# Source files
SOURCES = main.c parser.c

# Object files
OBJECTS = $(SOURCES:.c=.o)


# Default target
all: $(TARGET)


# Link object files into executable
$(TARGET): $(OBJECTS)
	$(CC) $(CFLAGS) $(OBJECTS) -o $(TARGET)


# Compile each .c file into .o file
%.o: %.c parser.h
	$(CC) $(CFLAGS) -c $< -o $@


# Remove compiled files
clean:
	rm -f $(OBJECTS) $(TARGET)