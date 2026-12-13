using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;

// Managed metadata stays independent of native chart/audio objects. Every
// callback resolves its own song ID, including overlapping menu previews.
internal sealed class LocalSong
{
    internal string Id = "", Title = "", Artist = "", Wav = "", Author = "RB3 Charts local export";
    internal double Duration;
    internal string DifficultyLabel="Unrated";
    internal JsonDocument? Data;

    internal static LocalSong Read(string manifest, bool packet)
    {
        var doc = JsonDocument.Parse(File.ReadAllText(manifest));
        try
        {
            var r = doc.RootElement;
            if(r.GetProperty("schema").GetInt32()!=1)throw new Exception("Unsupported RB3 export schema");
            // Packets are relocatable. Never trust an old computer's absolute
            // audio path when the WAV is stored beside song.json.
            string wav = packet ? Path.Combine(Path.GetDirectoryName(manifest)!, "audio.wav") : r.GetProperty("audio_path").GetString()!;
            if(!File.Exists(wav))throw new FileNotFoundException("Exported RB3 audio missing",wav);
            using(var stream = File.OpenRead(wav))
            using(var hash = SHA256.Create())
                if(!Convert.ToHexString(hash.ComputeHash(stream)).Equals(r.GetProperty("audio_sha256").GetString(),StringComparison.OrdinalIgnoreCase))throw new Exception("Exported RB3 audio hash mismatch");
            double duration=r.GetProperty("duration").GetDouble();
            if(!double.IsFinite(duration)||duration<1||duration>7200)throw new Exception("Invalid RB3 audio duration");
            string id = r.GetProperty("id").GetString()!;
            if(string.IsNullOrWhiteSpace(id) || !id.StartsWith("rb3-local-",StringComparison.Ordinal))throw new Exception("Invalid RB3 song ID");
            double previous=-1;
            long previousTick=-1;
            var notes=r.GetProperty("notes");
            if(notes.GetArrayLength()==0)throw new Exception("Empty RB3 chart");
            foreach(var n in notes.EnumerateArray())
            {
                double seconds=n.GetProperty("seconds").GetDouble();
                long tick=n.GetProperty("tick").GetInt64();
                int mask=n.GetProperty("mask").GetInt32();
                if(!double.IsFinite(seconds)||seconds<previous||seconds<0||seconds>duration||tick<0||tick<previousTick||mask<1||mask>31)throw new Exception("Invalid RB3 note");
                previous=seconds;previousTick=tick;
                if(n.GetProperty("sustains").GetArrayLength()>5)throw new Exception("Too many sustains");
                foreach(var s in n.GetProperty("sustains").EnumerateArray())
                {
                    double length=s.GetProperty("seconds").GetDouble();
                    int lane=s.GetProperty("mask").GetInt32();
                    if(!double.IsFinite(length)||length<=0||seconds+length>duration+.1||s.GetProperty("ticks").GetInt64()<=0||lane<=0||(lane & mask)!=lane)throw new Exception("Invalid RB3 sustain");
                }
            }
            long priorTick=-1;double priorTime=-1;
            var tempos=r.GetProperty("tempos");
            if(tempos.GetArrayLength()==0)throw new Exception("Missing tempo map");
            foreach(var t in tempos.EnumerateArray())
            {
                long tick=t.GetProperty("tick").GetInt64();
                double seconds=t.GetProperty("seconds").GetDouble(),quarter=t.GetProperty("quarter_seconds").GetDouble();
                if(tick<=priorTick||!double.IsFinite(seconds)||seconds<=priorTime||!double.IsFinite(quarter)||quarter<=0 || (priorTick==-1 && (tick!=0||seconds!=0)))throw new Exception("Invalid tempo map");
                priorTick=tick;priorTime=seconds;
            }
            string author="RB3 Charts local export";
            MeterMap.Read(r); // Validate before passing meter fields into native code.
            MeterMap.Resolution(r);
            if(r.TryGetProperty("charter",out var charter) && charter.ValueKind==JsonValueKind.String && !string.IsNullOrWhiteSpace(charter.GetString()))
                author=charter.GetString()!.Trim();
            else if(r.TryGetProperty("source_format",out var format) && format.GetString()?.StartsWith("authored-",StringComparison.Ordinal)==true)
                author="Unknown charter";
            string ratingLabel=r.TryGetProperty("difficulty_rating",out var rating)&&rating.TryGetProperty("label",out var label)?label.GetString()??"Unrated":"Unrated";
            return new LocalSong { DifficultyLabel=ratingLabel,Author=author,Id=id,Title=r.GetProperty("title").GetString()!,Artist=r.GetProperty("artist").GetString()!,Duration=duration,Wav=wav,Data=doc };
        }
        catch { doc.Dispose(); throw; }
    }
}

internal sealed record Meter(long Tick,int Numerator,int Denominator);
internal static class MeterMap
{
    internal static int Resolution(JsonElement root)
    {
        int resolution=root.TryGetProperty("resolution",out var value)?value.GetInt32():480;
        if(resolution<480||resolution>1000000||resolution%480!=0)throw new Exception("Invalid chart resolution");
        return resolution;
    }
    internal static Meter[] Read(JsonElement root)
    {
        if(!root.TryGetProperty("time_signatures",out var source))return new[]{new Meter(0,4,4)};
        var result=source.EnumerateArray().Select(s=>new Meter(s.GetProperty("tick").GetInt64(),s.GetProperty("numerator").GetInt32(),s.GetProperty("denominator").GetInt32())).ToArray();
        long previous=-1;
        if(result.Length==0||result[0].Tick!=0)throw new Exception("Missing initial meter");
        foreach(var m in result)
        {
            if(m.Tick<=previous||m.Numerator<1||m.Numerator>255||m.Denominator<1||m.Denominator>128||(m.Denominator & (m.Denominator-1))!=0)throw new Exception("Invalid meter map");
            previous=m.Tick;
        }
        return result;
    }
    internal static IEnumerable<(long Tick,bool Measure)> Beats(Meter[] meters,long endTick,int resolution=480)
    {
        for(int i=0;i<meters.Length;i++)
        {
            var m=meters[i];long end=i+1<meters.Length?Math.Min(endTick+1,meters[i+1].Tick):endTick+1;
            long step=4L*resolution/m.Denominator,beat=0;
            for(long tick=m.Tick;tick<end;tick+=step,beat++)yield return (tick,beat%m.Numerator==0);
        }
    }
}

internal static class SongLibrary
{
    internal static Dictionary<string,LocalSong> Load(string folder, Action<string> warning)
    {
        var result=new Dictionary<string,LocalSong>(StringComparer.Ordinal);
        var songs=Path.Combine(folder,"Songs");
        // Legacy manifests are only a fallback for installations without a
        // Songs directory, never a selector and never a duplicate entry.
        var manifests=Directory.Exists(songs)
            ? Directory.GetDirectories(songs).Where(d=>!Path.GetFileName(d).StartsWith(".",StringComparison.Ordinal)).OrderBy(d=>d,StringComparer.Ordinal).Select(d=>(Path.Combine(d,"song.json"),true))
            : new[]{(Path.Combine(folder,"active-song.json"),false)};
        foreach(var (manifest,packet) in manifests)
        {
            if(!File.Exists(manifest))continue;
            try
            {
                var song=LocalSong.Read(manifest,packet);
                if(!result.TryAdd(song.Id,song))
                {
                    song.Data?.Dispose();
                    warning($"Skipped duplicate song ID {song.Id}: {manifest}");
                }
            }
            catch(Exception e) { warning($"Skipped invalid song {manifest}: {e.Message}"); }
        }
        return result;
    }
}
