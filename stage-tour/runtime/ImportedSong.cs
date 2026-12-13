using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Security.Cryptography;
using Il2CppInterop.Runtime;
using RebirthCommon.Parsing;
using RebirthCommon.Parsing.GamePad;

internal static class ImportedSong
{
    internal static unsafe Chart MakeChart(LocalSong song)
    {
        var r=song.Data!.RootElement;
        int resolution=MeterMap.Resolution(r);
        var c=new Chart(resolution);
        c.SyncTrack.TempoMarkers.Clear();c.SyncTrack.TimeSigs.Clear();
        uint alignment=0;
        int tempoSize=IL2CPP.il2cpp_class_value_size(Il2CppClassPointerStore<Il2CppSystem.ValueTuple<long,Tempo>>.NativeClassPtr,ref alignment);
        foreach(var t in r.GetProperty("tempos").EnumerateArray())
        {
            var tempo=new Tempo { MicrosecondsPerQuarter=Microseconds.FromSeconds(t.GetProperty("quarter_seconds").GetDouble()),PositionInMicroseconds=Microseconds.FromSeconds(t.GetProperty("seconds").GetDouble()) };
            var tuple=new Il2CppSystem.ValueTuple<long,Tempo>(t.GetProperty("tick").GetInt64(),tempo);
            Buffer.MemoryCopy((void*)IL2CPP.il2cpp_object_unbox(tuple.Pointer),c.SyncTrack.TempoMarkers.AddUninitialized(),tempoSize,tempoSize);
        }
        var meters=MeterMap.Read(r);
        int sigSize=IL2CPP.il2cpp_class_value_size(Il2CppClassPointerStore<Il2CppSystem.ValueTuple<long,TimeSig>>.NativeClassPtr,ref alignment);
        var priorSignature=TimeSig.DEFAULT;long priorSignatureTick=0;
        foreach(var meter in meters)
        {
            var value=TimeSig.DEFAULT;
            value.Numerator=(byte)meter.Numerator;value.DenominatorExponent=(byte)System.Numerics.BitOperations.Log2((uint)meter.Denominator);
            value.PositionInMeasureTicks=priorSignature.PositionInMeasureTicks+priorSignature.QuarterTickOffsetToMeasureTicks(meter.Tick-priorSignatureTick,resolution);
            var sig=new Il2CppSystem.ValueTuple<long,TimeSig>(meter.Tick,value);
            Buffer.MemoryCopy((void*)IL2CPP.il2cpp_object_unbox(sig.Pointer),c.SyncTrack.TimeSigs.AddUninitialized(),sigSize,sigSize);
            priorSignature=value;priorSignatureTick=meter.Tick;
        }
        var source=r.GetProperty("notes").EnumerateArray().ToArray();
        int sustainCount=source.Sum(n=>n.GetProperty("sustains").GetArrayLength());
        var track=new GamePadTrack(5);
        // Existing earning windows use 16 quarter notes every 64 quarters.
        // This remains stable across meter changes; these are generated phrases.
        // Native Powers tuples contain absolute start/end microseconds.
        int powerCount=0;
        int powerSize=IL2CPP.il2cpp_class_value_size(Il2CppClassPointerStore<Il2CppSystem.ValueTuple<Microseconds,Microseconds>>.NativeClassPtr,ref alignment);
        long lastTick=source.Max(n=>n.GetProperty("tick").GetInt64());
        for(long startTick=4*4*resolution;startTick<=lastTick;startTick+=16*4*resolution)
        {
            long endTick=startTick+4*4*resolution;
            var phraseNotes=source.Where(n=>n.GetProperty("tick").GetInt64()>=startTick && n.GetProperty("tick").GetInt64()<endTick).ToArray();
            if(phraseNotes.Length<2)continue;
            var start=Microseconds.FromSeconds(phraseNotes[0].GetProperty("seconds").GetDouble()-.000001);
            var end=Microseconds.FromSeconds(phraseNotes[^1].GetProperty("seconds").GetDouble()+.000001);
            var power=new Il2CppSystem.ValueTuple<Microseconds,Microseconds>(start,end);
            Buffer.MemoryCopy((void*)IL2CPP.il2cpp_object_unbox(power.Pointer),track.Powers.AddUninitialized(),powerSize,powerSize);
            powerCount++;
        }
        for(int diff=0;diff<4;diff++)
        {
            var notes=TimedCollection<PadNote>.Create(source.Length);
            var sustains=TimedCollection<PadSustain>.Create(sustainCount);
            int si=0;
            for(int i=0;i<source.Length;i++)
            {
                var n=source[i];int mask=n.GetProperty("mask").GetInt32();
                notes.Ticks[i]=n.GetProperty("tick").GetInt64();
                notes.Microseconds[i]=Microseconds.FromSeconds(n.GetProperty("seconds").GetDouble());
                notes.Elements[i]=new PadNote {LaneMask=(PadLaneMask)mask,LaneCount=(byte)System.Numerics.BitOperations.PopCount((uint)mask),SustainIndex=si,SustainCount=(byte)n.GetProperty("sustains").GetArrayLength()};
                foreach(var s in n.GetProperty("sustains").EnumerateArray())
                {
                    // Parsing sustain buffers store absolute release positions, not lengths.
                    sustains.Ticks[si]=n.GetProperty("tick").GetInt64()+s.GetProperty("ticks").GetInt64();
                    sustains.Microseconds[si]=Microseconds.FromSeconds(n.GetProperty("seconds").GetDouble()+s.GetProperty("seconds").GetDouble());
                    sustains.Elements[si]=new PadSustain {LaneMask=(PadLaneMask)s.GetProperty("mask").GetInt32()};si++;
                }
            }
            track.Difficulties[diff]=new SustainedDifficulty<PadNote,PadSustain> {_Notes_k__BackingField=notes,_Sustains_k__BackingField=sustains};
        }
        c._FiveLanePad_k__BackingField=track;
        c._endTime=Microseconds.FromSeconds(song.Duration);
        c._noteEndTime=Microseconds.FromSeconds(source.Max(n=>n.GetProperty("seconds").GetDouble()+n.GetProperty("sustains").EnumerateArray().Select(s=>s.GetProperty("seconds").GetDouble()).DefaultIfEmpty(0).Max()));
        int beatIndex=0;
        // Bound iteration by the positive tempo map, then stop at the audio end.
        double minQuarter=r.GetProperty("tempos").EnumerateArray().Min(t=>t.GetProperty("quarter_seconds").GetDouble());
        long endBeatTick=checked((long)Math.Ceiling((song.Duration+2)/minQuarter*resolution));
        foreach(var beat in MeterMap.Beats(meters,endBeatTick,resolution))
        {
            var time=c.SyncTrack.QuarterTicksToTime(beat.Tick);
            if(time.Value>c._endTime.Value+2000000)break;
            var type=beat.Measure?BeatlineType.Measure:BeatlineType.Strong;beatIndex++;
            c.BeatMap.Add(ref time,ref type);
            if(beatIndex>100000)throw new Exception("Invalid beat map");
        }
        c.BeatMap.RefreshCaches();
        Plugin.Logger.LogInfo($"RB3 chart constructed [{song.Id}]: {source.Length} events, {sustainCount} independent sustains, {beatIndex} beats, {powerCount} Star Power phrases");
        return c;
    }
}
