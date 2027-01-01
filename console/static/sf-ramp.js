// The one safety-factor colour ramp: pics.py (the stored pictures) reads the JSON on the SF_RAMP line.
// Low SF is the hot, dangerous end; at or above the cap the surface shows the calm "passed" colour (light moss). Each stop is lighter than the one before, so the order also shows in grey.
export const SF_RAMP = {"cap": 10, "stops": ["#B3301E", "#E06A24", "#F2A54A", "#A9CC8C", "#C6DDB0"]};
