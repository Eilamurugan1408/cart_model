import numpy as np
import pandas as pd

np.random.seed(42)
n = 300

video      = np.random.randint(0, 101, n)
quiz       = np.random.randint(20, 101, n)
logins     = np.random.randint(0, 15, n)
assignment = np.random.randint(0, 101, n)
forum      = np.random.randint(0, 20, n)
attendance = np.random.randint(40, 101, n)
time_on    = np.random.randint(10, 300, n)

def label(v, q, l):
    if v < 40:
        return "Disengaged" if q < 50 else "At-risk"
    else:
        return "Engaged" if l >= 3 else "At-risk"

labels = [label(video[i], quiz[i], logins[i]) for i in range(n)]

df = pd.DataFrame({
    "video_completion": video,
    "quiz_avg":         quiz,
    "login_freq":       logins,
    "assignment_rate":  assignment,
    "forum_posts":      forum,
    "attendance":       attendance,
    "time_on_platform": time_on,
    "engagement":       labels
})

df.to_csv("students.csv", index=False)
print(f"Dataset saved: students.csv ({n} rows)")
print(df["engagement"].value_counts())
