import time
print()
moons = [
    "  🌒 loading   ",
    "  🌓 loading.  ",
    "  🌔 loading.  ",
    "  🌕 loading.. ",
    "  🌖 loading.. ",
    "  🌗 loading...",
    "  🌘 loading...",
    "  🌑 loading   ",
]
for moon in moons * 7:
    time.sleep(0.11)
    print("\033[2A")
    print(moon)
time.sleep(0.08)
print("\033[2A")
print("  🌚 finished. ")
