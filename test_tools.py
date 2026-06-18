import os
from pathlib import Path
from tools import run_command, read_file, write_file, patch_file, list_dir, search_grep

def test_all():
    print("Testing write_file...")
    test_path = "test_file_temp.txt"
    res = write_file(test_path, "Hello world\nThis is a test file.\n")
    print(res)
    
    print("\nTesting read_file...")
    res = read_file(test_path, 1, 2)
    print(res)
    
    print("\nTesting patch_file...")
    res = patch_file(test_path, "This is a test file.", "This is a patched file.")
    print(res)
    
    print("\nReading patched file...")
    res = read_file(test_path)
    print(res)
    
    print("\nTesting list_dir...")
    res = list_dir(".")
    print(res)
    
    print("\nTesting search_grep...")
    res = search_grep("patched", ".", "test_file_temp.txt")
    print(res)
    
    print("\nTesting run_command...")
    res = run_command("echo 'Testing shell command'")
    print(res)
    
    # Cleanup
    if os.path.exists(test_path):
        os.remove(test_path)
    print("\nAll tests completed!")

if __name__ == "__main__":
    test_all()
