import myutil_india

day_slices, hour_slices = myutil_india.generate_time_slices(
    T=720,
    prior_days=3,
    prior_hours=4,
    interested_clocks=list(range(24)),
    begin=0,
    end=30
)

print("Number of day slices:", len(day_slices))
print("Number of hour slices:", len(hour_slices))

print("\nFirst 5 day slices:")
print(day_slices[:5])

print("\nFirst 5 hour slices:")
print(hour_slices[:5])