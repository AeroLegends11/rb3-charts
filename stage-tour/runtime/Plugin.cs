using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Reflection;
using System.Collections.Generic;
using BepInEx;
using BepInEx.Unity.IL2CPP;
using BepInEx.Logging;
using HarmonyLib;
using Il2CppInterop.Runtime;
using Il2CppInterop.Runtime.InteropTypes.Arrays;
using RebirthCommon.Song;
using RebirthCommon.Parsing;
using RebirthCommon.Parsing.GamePad;
using RebirthClient.Common.Song;
using RebirthClient.Common.Audio;
using RebirthClient.Common.Loading;
using Cysharp.Threading.Tasks;

[BepInPlugin("local.rb3.stagetourbridge", "RB3 Custom Song Library", "0.3.0")]
public sealed class Plugin : BasePlugin
{
    internal static ManualLogSource Logger = null!;
    internal static Dictionary<string,LocalSong> Songs = new(StringComparer.Ordinal);
    internal static readonly Dictionary<string,SongNode> Nodes = new(StringComparer.Ordinal);
    internal static readonly Dictionary<IntPtr, Playback> Audio = new();
    public override void Load()
    {
        Logger = Log;
        string folder = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location)!;
        Songs = SongLibrary.Load(folder, message => Log.LogWarning(message));
        if(Songs.Count == 0 && File.Exists(Path.Combine(folder,"synthetic.wav")))
        {
            var synthetic = new LocalSong { Id="rb3-local-synthetic-001", Title="AAA RB3 Bridge Test", Artist="Local Synthetic Test",Duration=30,Wav=Path.Combine(folder,"synthetic.wav") };
            Songs.Add(synthetic.Id,synthetic);
        }
        new Harmony("local.rb3.stagetourbridge").PatchAll();
        AddComponent<CatalogOverlay>();
        foreach(var song in Songs.Values) Log.LogInfo($"Library song: {song.Id} | {song.Title} | {song.Duration:F3} sec");
        Log.LogInfo($"Custom song library loaded: {Songs.Count} songs, Arcade 5-Lane.");
    }
    internal static T Copy<T>(T from, T to)
    {
        foreach (var p in typeof(T).GetProperties(BindingFlags.Instance|BindingFlags.Public|BindingFlags.DeclaredOnly))
            if(p.CanRead && p.CanWrite && p.GetIndexParameters().Length == 0)
            {
                try { p.SetValue(to, p.GetValue(from)); }
                catch(TargetInvocationException e) when(p.PropertyType.Name.StartsWith("Nullable") && e.InnerException is NullReferenceException) { }
            }
        return to;
    }
    internal static unsafe Chart MakeChart(LocalSong song)
    {
        if (song.Data != null) return ImportedSong.MakeChart(song);
        Logger.LogInfo("CHART begin");
        var c = new Chart(480);
        Logger.LogInfo("CHART allocated");
        var tempo = new Il2CppSystem.ValueTuple<long, Tempo>(0, Tempo.DEFAULT);
        var sig = new Il2CppSystem.ValueTuple<long, TimeSig>(0, TimeSig.DEFAULT);
        Logger.LogInfo("CHART tempo values ready");
        c.SyncTrack.TempoMarkers.Clear();
        c.SyncTrack.TimeSigs.Clear();
        // Generic by-ref wrappers pass a boxed object address instead of value bytes.
        // Copy the unboxed IL2CPP tuple into the native list's allocated slot.
        uint alignment = 0;
        int tempoSize = IL2CPP.il2cpp_class_value_size(Il2CppClassPointerStore<Il2CppSystem.ValueTuple<long, Tempo>>.NativeClassPtr, ref alignment);
        int sigSize = IL2CPP.il2cpp_class_value_size(Il2CppClassPointerStore<Il2CppSystem.ValueTuple<long, TimeSig>>.NativeClassPtr, ref alignment);
        Buffer.MemoryCopy((void*)IL2CPP.il2cpp_object_unbox(tempo.Pointer), c.SyncTrack.TempoMarkers.AddUninitialized(), tempoSize, tempoSize);
        Buffer.MemoryCopy((void*)IL2CPP.il2cpp_object_unbox(sig.Pointer), c.SyncTrack.TimeSigs.AddUninitialized(), sigSize, sigSize);
        Logger.LogInfo($"SYNC check 5sec={c.SyncTrack.TimeToQuarterTicks(Microseconds.FromSeconds(5))} ticks, measure={c.SyncTrack.TimeToMeasureTicks(Microseconds.FromSeconds(5))}");
        Logger.LogInfo("CHART sync ready");
        var track = new GamePadTrack(5);
        Logger.LogInfo("CHART pad track ready");
        for(int diff=0;diff<4;diff++)
        {
            var d = new SustainedDifficulty<PadNote,PadSustain>();
            Logger.LogInfo("CHART difficulty " + diff);
            var notes = TimedCollection<PadNote>.Create(40);
            Logger.LogInfo("CHART notes allocated");
            for(int i=0;i<40;i++)
            {
                double time = 5 + i * .5;
                int mask = 1 << (i % 5);
                if(i>=20) mask |= 1 << ((i+2)%5);
                notes.Ticks[i] = (long)(time * 960);
                notes.Microseconds[i] = Microseconds.FromSeconds(time);
                notes.Elements[i] = new PadNote { LaneMask=(PadLaneMask)mask, LaneCount=(byte)(i>=20?2:1), SustainIndex=0, SustainCount=0 };
            }
            d._Notes_k__BackingField = notes;
            d._Sustains_k__BackingField = TimedCollection<PadSustain>.Create(0);
            track.Difficulties[diff] = d;
        }
        Logger.LogInfo($"CHART verify first={track.Expert.Notes.Ticks[0]}us={track.Expert.Notes.Microseconds[0].Value}mask={track.Expert.Notes.Elements[0].LaneMask} last={track.Expert.Notes.Elements[39].LaneMask}");
        Logger.LogInfo("CHART notes ready");
        c._FiveLanePad_k__BackingField = track;
        c._endTime = Microseconds.FromSeconds(30);
        c._noteEndTime = Microseconds.FromSeconds(24.5);
        for(int i=0;i<=60;i++)
        {
            var time = Microseconds.FromSeconds(i*.5);
            var beat = i%4==0 ? BeatlineType.Measure : BeatlineType.Strong;
            c.BeatMap.Add(ref time, ref beat);
        }
        c.BeatMap.RefreshCaches();
        Logger.LogInfo("Constructed custom chart: 40 notes, including 20 chords.");
        return c;
    }
}
[HarmonyPatch(typeof(LoadSongChartRoutine),nameof(LoadSongChartRoutine.Begin))]
static class ChartRoutine
{
    static bool Prefix(LoadSongChartRoutine __instance,ref UniTask __result)
    {
        if(!Plugin.Songs.TryGetValue(__instance._song.Id,out var local)) return true;
        Plugin.Logger.LogInfo("Custom chart routine entered");
        __instance._ChartResult_k__BackingField=Plugin.MakeChart(local);
        __instance._Result_k__BackingField=RoutineResult.SuccessfulResult;
        __result=UniTask.CompletedTask;
        Plugin.Logger.LogInfo("Custom chart routine completed");
        return false;
    }
}
[HarmonyPatch(typeof(LoadSongAudioRoutine),nameof(LoadSongAudioRoutine.Begin))]
static class AudioRoutine
{
    static bool Prefix(LoadSongAudioRoutine __instance,ref UniTask __result)
    {
        if(!Plugin.Songs.TryGetValue(__instance._song.Id,out var local)) return true;
        Plugin.Logger.LogInfo("Custom audio routine entered");
        SongAudio audio=null!;
        AudioLoad.Prefix(__instance._song,1f,ref audio);
        __instance._SongAudioResult_k__BackingField=audio;
        __instance._Result_k__BackingField=RoutineResult.SuccessfulResult;
        __result=UniTask.CompletedTask;
        Plugin.Logger.LogInfo("Custom audio routine completed");
        return false;
    }
}
[HarmonyPatch(typeof(LoadSongLipSyncRoutine),nameof(LoadSongLipSyncRoutine.Begin))]
static class LipSyncRoutine
{
    static bool Prefix(LoadSongLipSyncRoutine __instance,ref UniTask __result)
    {
        if(!Plugin.Songs.TryGetValue(__instance._song.Id,out var local)) return true;
        var lip = new LipSyncData();
        lip.Visemes.Add(new LipSyncViseme { _Position_k__BackingField = Microseconds.FromSeconds(0), _Weight_k__BackingField=0, _OriginalWord_k__BackingField="" });
        lip.Visemes.Add(new LipSyncViseme { _Position_k__BackingField = Microseconds.FromSeconds(local.Duration+1), _Weight_k__BackingField=0, _OriginalWord_k__BackingField="" });
        __instance._LipSyncResult_k__BackingField=lip;
        __instance._Result_k__BackingField=RoutineResult.SuccessfulResult;
        __result=UniTask.CompletedTask;
        Plugin.Logger.LogInfo("Custom lip-sync routine completed (instrumental)");
        return false;
    }
}

[HarmonyPatch(typeof(SongContainer), nameof(SongContainer.LoadSongs))]
static class Register
{
    static void Postfix(ref SongContainer __result)
    {
        try
        {
            var original = __result;
            var template = original._songList[0];
            var stockRatings=original._songList.ToArray().Select(s=>s.Difficulties.FiveLanePad.Expert).Where(r=>r.HasValue).Select(r=>r.Value.Rating).ToArray();
            if(stockRatings.Length>0)Plugin.Logger.LogInfo($"Stock five-lane rating range: {stockRatings.Min()} to {stockRatings.Max()}");
            var additions = new List<SongEntry>();
            foreach(var local in Plugin.Songs.Values)
            {
                if(original.SongsByID.ContainsKey(local.Id))continue;
            var song = Plugin.Copy(template.Song, new SongInfo());
            song.Name = new StringGroup(local.Title);
            song.Artist = new Il2CppReferenceArray<StringGroup>(new[]{new StringGroup(local.Artist)});
            song.Album = new StringGroup(local.Data!=null && local.Data.RootElement.TryGetProperty("album",out var album) && !string.IsNullOrWhiteSpace(album.GetString()) ? album.GetString()! : "RB3 Bridge");
            song.Year = local.Data!=null && local.Data.RootElement.TryGetProperty("year",out var year) && int.TryParse(year.ToString(),out var parsedYear) && parsedYear>=1000 && parsedYear<=9999 ? parsedYear : 0;
            song.AlbumTrack = 0;
            if (local.Data != null)
            {
                var bpms=local.Data.RootElement.GetProperty("tempos").EnumerateArray().Select(t=>(float)(60/t.GetProperty("quarter_seconds").GetDouble())).ToArray();
                song.BPM=new Il2CppStructArray<float>(new[]{bpms.Min(),bpms.Max()});
            }
            else song.BPM=new Il2CppStructArray<float>(new[]{120f});
            song.SongLength = (int)Math.Ceiling(local.Duration*1000);
            var chart = Plugin.Copy(template.Chart, new ChartInfo());
            chart.PreviewStart = 5000;
            chart.Author = new Il2CppStringArray(new[]{local.Author});
            chart.ChartHash = new Il2CppStructArray<byte>(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(local.Id)));
            chart.AudioHash = new Il2CppStructArray<byte>(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(local.Wav)));
            var difficulty = new DifficultyInfo();
            if(local.Data!=null && local.Data.RootElement.TryGetProperty("difficulty_rating",out var rating))
            {
                float ReadUnit(JsonElement value,string name)=>Math.Clamp(value.GetProperty(name).GetSingle(),0f,1f);
                var categories=rating.GetProperty("categories");
                var radar=new PadIntensityRadar { Rating=ReadUnit(rating,"rating"),Density=ReadUnit(categories,"density"),Peak=ReadUnit(categories,"peak"),Chords=ReadUnit(categories,"chords"),Sustains=ReadUnit(categories,"sustains"),Rhythms=ReadUnit(categories,"rhythms"),PeakPosition=rating.GetProperty("peak_position").GetDouble() };
                var value=new Il2CppSystem.Nullable<PadIntensityRadar>(radar);
                difficulty.FiveLanePad=new RadarGroup<PadIntensityRadar>{Expert=value,Hard=value,Medium=value,Easy=value};
                difficulty.Band=radar.Rating;
            }
            var entry = new SongEntry(local.Id, song, chart, difficulty, template.Settings, template.Credits);
            entry.IsEnabled = true;
            additions.Add(entry);
            }
            var songs = original._songList.ToArray().Concat(additions).ToArray();
            var hidden = new Il2CppSystem.Collections.Generic.List<SongEntry>();
            foreach(var pair in original.SongsByID) if(!songs.Any(s=>s.Id==pair.Key)) hidden.Add(pair.Value);
            var genres = new Il2CppSystem.Collections.Generic.SortedDictionary<string,Il2CppSystem.Collections.Generic.List<string>>();
            foreach(var item in songs) SongContainer.TryAddGenres(item.Song, genres);
            __result = SongContainer.SortEntries(new Il2CppReferenceArray<SongEntry>(songs), hidden, genres);
            Plugin.Logger.LogInfo($"Registered {additions.Count} custom songs; {original.Count} -> {__result.Count}");
        }
        catch(Exception e){Plugin.Logger.LogError(e);}
    }
}
[HarmonyPatch(typeof(SongManager), nameof(SongManager.GetSongNode))]
static class GetNode
{
    static bool Prefix(string id, ref SongNode __result)
    {
        if(!Plugin.Songs.ContainsKey(id)) return true;
        if(!Plugin.Nodes.TryGetValue(id,out var node))
        {
            node = new SongNode(IL2CPP.il2cpp_object_new(Il2CppClassPointerStore<SongNode>.NativeClassPtr));
            node._Id_k__BackingField = id;
            Plugin.Nodes.Add(id,node);
        }
        __result = node;
        return false;
    }
}
[HarmonyPatch(typeof(SongNode), nameof(SongNode.PreloadData))]
static class Preload
{
    static bool Prefix(SongNode __instance, ref UniTask __result)
    { if(!Plugin.Songs.TryGetValue(__instance.Id,out var local)) return true; Plugin.Logger.LogInfo("NODE preload begin"); __result=UniTask.CompletedTask; Plugin.Logger.LogInfo("NODE preload done"); return false; }
}
static class ChartLoad
{
    static bool Prefix(SongNode __instance, ref Chart __result)
    { if(!Plugin.Songs.TryGetValue(__instance.Id,out var local)) return true; __result=Plugin.MakeChart(local); return false; }
}
static class LipSyncLoad
{
    static bool Prefix(SongNode __instance, ref LipSyncData __result)
    { if(!Plugin.Songs.TryGetValue(__instance.Id,out var local)) return true; __result=new LipSyncData(); return false; }
}
[HarmonyPatch]
static class NodeCleanup
{
    static IEnumerable<MethodBase> TargetMethods() => new[]{AccessTools.Method(typeof(SongNode),"_Dispose"),AccessTools.Method(typeof(SongNode),"Dispose")};
    static bool Prefix(SongNode __instance) => !Plugin.Songs.ContainsKey(__instance.Id);
}
internal sealed class Playback
{
    internal FMOD.Sound Sound;
    internal FMOD.Channel Channel;
    internal bool Disposed;
    internal uint Position;
}
static class AudioLoad
{
    static MethodBase TargetMethod() => typeof(BankSongAudio).GetMethods().Single(m=>m.Name=="Load" && m.GetParameters().Last().ParameterType==typeof(Il2CppStructArray<RebirthCommon.Info.SongStem>));
    internal static bool Prefix(SongEntry song, float speed, ref SongAudio __result)
    {
        if(!Plugin.Songs.TryGetValue(song.Id,out var local)) return true;
        var p = new Playback();
        var core = AudioManager.CoreApi;
        var result = core.createSound(local.Wav, FMOD.MODE.DEFAULT, out p.Sound);
        if(result!=FMOD.RESULT.OK) throw new Exception("Custom WAV: "+result);
        result = core.playSound(p.Sound, AudioManager.MasterChannelGroup, true, out p.Channel);
        if(result!=FMOD.RESULT.OK) throw new Exception("Custom playback: "+result);
        p.Channel.setPitch(speed);
        var a = new SongAudio(IL2CPP.il2cpp_object_new(Il2CppClassPointerStore<SongAudio>.NativeClassPtr));
        a._Name_k__BackingField=local.Id; a._LengthMS_k__BackingField=(int)Math.Ceiling(local.Duration*1000); a._Length_k__BackingField=local.Duration; a._Speed_k__BackingField=speed;
        Plugin.Audio[a.Pointer]=p; __result=a;
        Plugin.Logger.LogInfo("Loaded local WAV using FMOD: " + local.Title);
        return false;
    }
}
[HarmonyPatch(typeof(RebirthClient.Menu.MusicLibrary.PreviewContext),"Create")]
static class PreviewLoad
{
    static bool Prefix(SongEntry entry,float speed,Il2CppSystem.Threading.CancellationTokenSource tokenSource,ref UniTask<RebirthClient.Menu.MusicLibrary.PreviewContext> __result)
    {
        if(!Plugin.Songs.ContainsKey(entry.Id))return true;
        SongAudio audio=null!;
        AudioLoad.Prefix(entry,speed,ref audio);
        var preview=new RebirthClient.Menu.MusicLibrary.PreviewContext(audio,5000,25000,250,tokenSource);
        __result=new UniTask<RebirthClient.Menu.MusicLibrary.PreviewContext>(preview);
        return false;
    }
}
[HarmonyPatch]
static class AudioVoids
{
    static IEnumerable<MethodBase> TargetMethods() => typeof(SongAudio).GetMethods().Where(m=>new[]{"SetPlaying","SetPosition","SetPositionMS","SetSpeed","SetVolume","SetMute","MuteStem","SetWhammy","ResetStemMuting","Dispose","_Dispose"}.Contains(m.Name));
    static bool Prefix(SongAudio __instance, MethodBase __originalMethod, object[] __args)
    {
        if(__instance == null || !Plugin.Audio.TryGetValue(__instance.Pointer,out var p)) return true;
        switch(__originalMethod.Name)
        {
            case "SetPlaying": p.Channel.setPaused(!(bool)__args[0]); break;
            case "SetPosition": p.Position=(uint)Math.Max(0,(double)__args[0]*1000); p.Channel.setPosition(p.Position,FMOD.TIMEUNIT.MS); break;
            case "SetPositionMS": p.Position=(uint)Math.Max(0,(double)__args[0]); p.Channel.setPosition(p.Position,FMOD.TIMEUNIT.MS); break;
            case "SetSpeed": p.Channel.setPitch((float)__args[0]); __instance._Speed_k__BackingField=(float)__args[0]; break;
            case "SetVolume": p.Channel.setVolume((float)__args[0]); break;
            case "SetMute": p.Channel.setMute((bool)__args[0]); break;
            case "Dispose": case "_Dispose": if(!p.Disposed){p.Channel.stop();p.Sound.release();p.Disposed=true;__instance._disposed=true;} break;
        }
        return false;
    }
}
[HarmonyPatch(typeof(SongAudio),nameof(SongAudio.GetPositionMS))]
static class PositionMs
{
    internal static int Read(Playback p){if(p.Channel.getPosition(out var n,FMOD.TIMEUNIT.MS)==FMOD.RESULT.OK)p.Position=n;return (int)p.Position;}
    static bool Prefix(SongAudio __instance,ref int __result){if(__instance == null || !Plugin.Audio.TryGetValue(__instance.Pointer,out var p))return true;__result=Read(p);return false;}
}
[HarmonyPatch(typeof(SongAudio),nameof(SongAudio.GetPosition))]
static class PositionSeconds
{
    static bool Prefix(SongAudio __instance,ref double __result){if(__instance == null || !Plugin.Audio.TryGetValue(__instance.Pointer,out var p))return true;__result=PositionMs.Read(p)/1000.0;return false;}
}
[HarmonyPatch]
static class AudioBools
{
    static IEnumerable<MethodBase> TargetMethods()=>new[]{AccessTools.Method(typeof(SongAudio),"IsReady"),AccessTools.Method(typeof(SongAudio),"IsPlaying"),AccessTools.Method(typeof(SongAudio),"CheckInstance")};
    static bool Prefix(SongAudio __instance,MethodBase __originalMethod,ref bool __result)
    {
        if(__instance == null || !Plugin.Audio.TryGetValue(__instance.Pointer,out var p))return true;
        __result=!p.Disposed;
        if(__originalMethod.Name=="IsPlaying"){p.Channel.getPaused(out var paused);p.Channel.isPlaying(out var playing);__result=playing&&!paused;}
        return false;
    }
}
[HarmonyPatch(typeof(SongAudio),nameof(SongAudio.GetPlaybackState))]
static class AudioState
{
    static bool Prefix(SongAudio __instance,ref FMOD.Studio.PLAYBACK_STATE __result)
    {if(__instance == null || !Plugin.Audio.TryGetValue(__instance.Pointer,out var p))return true;p.Channel.isPlaying(out var playing);__result=playing?FMOD.Studio.PLAYBACK_STATE.PLAYING:FMOD.Studio.PLAYBACK_STATE.STOPPED;return false;}
}
[HarmonyPatch(typeof(SongAudio.__c__DisplayClass40_0),nameof(SongAudio.__c__DisplayClass40_0._MeasureLatency_b__0))]
static class Latency
{
    static bool Prefix(SongAudio.__c__DisplayClass40_0 __instance,ref SongAudioLatency __result)
    {if(__instance.__4__this == null || !Plugin.Audio.ContainsKey(__instance.__4__this.Pointer))return true;Plugin.Logger.LogInfo("Custom audio latency callback");__result=new SongAudioLatency();return false;}
}
