# Changing time signatures

Authored MIDI and .chart imports now retain their time-signature maps in the game packet. Meter positions are scaled to a common multiple of 480 and the source resolution. Invalid numerators, denominators and positions remain rejected. The runtime populates native TimeSig markers, uses the native conversion for measure-position metadata, and draws beat/measure lines from each meter segment. Existing packets without this field default to 4/4.

Protected behavior: source audio, note attacks, lane assignments, sustains and tempo conversion are unchanged. The existing generated power windows remain 16 quarters long every 64 quarters; their cadence does not follow changing measures. Original authored power phrases remain preserved in the source but are not played verbatim. Generated Autochart export restrictions are unchanged.

Check sync in gameplay after conversion.
