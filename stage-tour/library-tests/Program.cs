using System;
using System.IO;
using System.Text.Json;
using System.Security.Cryptography;
using System.Collections.Generic;
using System.Linq;

var root=Path.Combine(Path.GetTempPath(),"rb3-library-test-"+Guid.NewGuid());
Directory.CreateDirectory(root);
int checks=0;
void Check(bool value,string message){if(!value)throw new Exception(message);checks++;}
void Packet(string folder,string id,double duration,byte audio,string? charter=null,string source_format="generated")
{
    Directory.CreateDirectory(folder);
    var bytes=new[]{audio};File.WriteAllBytes(Path.Combine(folder,"audio.wav"),bytes);
    File.WriteAllText(Path.Combine(folder,"song.json"),JsonSerializer.Serialize(new {
        schema=1,id,title=id,artist="Fixture",duration,charter,source_format,audio_path="X:/old-computer/audio.wav",
        audio_sha256=Convert.ToHexString(SHA256.HashData(bytes)),
        notes=new[]{new{seconds=1.0,tick=480,mask=1,sustains=Array.Empty<object>()}},
        tempos=new[]{new{tick=0,seconds=0.0,quarter_seconds=1.0}}
    }));
}
try
{
    var meterDoc=JsonDocument.Parse("{\"time_signatures\":[{\"tick\":0,\"numerator\":3,\"denominator\":4},{\"tick\":1440,\"numerator\":7,\"denominator\":8}]}");
    var meterBeats=MeterMap.Beats(MeterMap.Read(meterDoc.RootElement),3360).ToArray();
    Check(meterBeats.Where(b=>b.Measure).Select(b=>b.Tick).SequenceEqual(new long[]{0,1440,3120}),"3/4 to 7/8 measure boundaries must follow authored meter");
    Check(meterBeats.Any(b=>b.Tick==1680&&!b.Measure),"7/8 uses eighth-note beat lines");
    var legacyMeter=JsonDocument.Parse("{}");
    Check(MeterMap.Beats(MeterMap.Read(legacyMeter.RootElement),3840).Where(b=>b.Measure).Select(b=>b.Tick).SequenceEqual(new long[]{0,1920,3840}),"Legacy 4/4 measure lines remain unchanged");
    bool invalidMeter=false;
    try{MeterMap.Read(JsonDocument.Parse("{\"time_signatures\":[{\"tick\":0,\"numerator\":4,\"denominator\":3}]}").RootElement);}catch{invalidMeter=true;}
    Check(invalidMeter,"Invalid meter denominators must be rejected");
    var fine=JsonDocument.Parse("{\"resolution\":960}");
    Check(MeterMap.Resolution(fine.RootElement)==960,"Fine source resolution must reach runtime");
    Check(MeterMap.Beats(new[]{new Meter(0,4,4)},7680,960).Where(b=>b.Measure).Select(b=>b.Tick).SequenceEqual(new long[]{0,3840,7680}),"Fine resolution must preserve measure duration");
    var songs=Path.Combine(root,"Songs");
    Packet(Path.Combine(songs,"a"),"rb3-local-a",10,1);
    Packet(Path.Combine(songs,"b"),"rb3-local-b",20,2,"AlexTaylor","authored-midi");
    File.Copy(Path.Combine(songs,"b/song.json"),Path.Combine(root,"active-song.json"));
    var warnings=new List<string>();
    var library=SongLibrary.Load(root,warnings.Add);
    Check(library.Count==2,"Both exported songs must load despite legacy active selection");
    Check(library["rb3-local-a"].Duration==10 && library["rb3-local-b"].Duration==20,"Song metadata must remain independent");
    Check(library["rb3-local-a"].Wav!=library["rb3-local-b"].Wav,"Audio paths must remain independent");
    Check(File.Exists(library["rb3-local-a"].Wav),"Moved packets must use adjacent WAV");
    Check(warnings.Count==0,"Valid packets should not warn");
    Check(library["rb3-local-b"].Author=="AlexTaylor","Authored chart credit must reach game metadata");
    Check(library["rb3-local-a"].Author=="RB3 Charts local export","Legacy generated credit must remain valid");
    Packet(Path.Combine(songs,"duplicate"),"rb3-local-a",30,3);
    Packet(Path.Combine(songs,"corrupt"),"rb3-local-corrupt",30,4);
    File.WriteAllBytes(Path.Combine(songs,"corrupt/audio.wav"),new byte[]{9});
    Packet(Path.Combine(songs,".export-incomplete"),"rb3-local-incomplete",30,5);
    library=SongLibrary.Load(root,warnings.Add);
    Check(library.Count==2,"Duplicate, corrupt and partial packets must not break valid songs");
    Check(warnings.Count==2,"Duplicate and corrupt packets should be reported");
    Check(library["rb3-local-a"].Duration==10,"Duplicate IDs must not overwrite the first song");
    Packet(Path.Combine(songs,"zero"),"rb3-local-zero",0,6);
    Packet(Path.Combine(songs,"subsecond"),"rb3-local-subsecond",.5,7);
    Packet(Path.Combine(songs,"unknown-author"),"rb3-local-unknown-author",10,8,null,"authored-midi");
    library=SongLibrary.Load(root,warnings.Add);
    Check(!library.ContainsKey("rb3-local-zero") && !library.ContainsKey("rb3-local-subsecond"),"Zero-display durations must not enter playable library");
    Check(library["rb3-local-unknown-author"].Author=="Unknown charter","Missing authored credits must not be attributed to the generator");
    var legacy=Path.Combine(root,"legacy");Directory.CreateDirectory(legacy);
    var legacyJson=File.ReadAllText(Path.Combine(songs,"a/song.json")).Replace("X:/old-computer/audio.wav",Path.Combine(songs,"a/audio.wav").Replace("\\","/"));
    File.WriteAllText(Path.Combine(legacy,"active-song.json"),legacyJson);
    Check(SongLibrary.Load(legacy,warnings.Add).Count==1,"Legacy-only installation should still load");
    Console.WriteLine($"PASS: {checks} library checks (multi-song, isolation, relocation, legacy, duplicates, corrupt and partial exports).");
    if(args.Length>0)
    {
        var actual=SongLibrary.Load(args[0],Console.WriteLine);
        foreach(var song in actual.Values)Console.WriteLine($"REAL: {song.Id}: {song.Title}, {song.Duration:F3}s");
        if(actual.Count<2)throw new Exception("Expected both installed real-song packets");
    }
}
finally
{
    // Only the unique test-created directory is removed.
    if(Path.GetFullPath(root).StartsWith(Path.GetFullPath(Path.GetTempPath()),StringComparison.OrdinalIgnoreCase))Directory.Delete(root,true);
}
