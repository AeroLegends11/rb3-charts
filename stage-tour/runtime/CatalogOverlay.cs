using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Diagnostics;
using System.Text.Json;
using UnityEngine;

// A separate menu overlay; does not change gameplay input, chart notes or
// the game's stock sorting. Open with F8 while in a menu.
public sealed class CatalogOverlay : MonoBehaviour
{
    bool visible, byAuthor;
    static string Normalize(string text) => new string(text.Where(char.IsLetterOrDigit).Select(char.ToLowerInvariant).ToArray());
    string query="", notice="Use the game's Artist filter to select a song for play.";
    int page;
    GUIStyle? labelStyle, buttonStyle, textStyle;
    void Label(Rect rect,string text) => GUI.Label(rect,text,labelStyle!);
    bool Button(Rect rect,string text) => GUI.Button(rect,text,buttonStyle!);
    DateTime lastLaunch=DateTime.MinValue;
    public CatalogOverlay(IntPtr pointer) : base(pointer) { }
    public void OnGUI()
    {
        try
        {
            var e=Event.current;
            if(e!=null && e.type==EventType.KeyDown && e.keyCode==KeyCode.F8)
            {visible=!visible;e.Use();}
            if(!visible)return;
            labelStyle ??= new GUIStyle(GUI.skin.label){fontSize=20};
            buttonStyle ??= new GUIStyle(GUI.skin.button){fontSize=18};
            textStyle ??= new GUIStyle(GUI.skin.textField){fontSize=20};
            float width=Math.Min(Screen.width-40,1400),height=Math.Min(Screen.height-40,800);
            var oldColor=GUI.color;GUI.color=new Color(.035f,.035f,.045f,.98f);
            GUI.DrawTexture(new Rect(20,20,width,height),Texture2D.whiteTexture);GUI.color=oldColor;
            GUI.Box(new Rect(20,20,width,height),"Custom song library — Installed on this PC (F8 to close)");
            Label(new Rect(40,50,100,24),"Find songs:");
            var next=GUI.TextField(new Rect(140,50,width-360,32),query,textStyle!);
            if(next!=query){query=next;page=0;}
            if(Button(new Rect(width-200,50,200,32),byAuthor?"Sort: Charter":"Sort: Artist")){byAuthor=!byAuthor;page=0;}
            if(Button(new Rect(40,92,330,36),"Find / download more songs"))LaunchCatalog();
            if(Button(new Rect(385,92,120,36),"Close"))visible=false;
            Label(new Rect(40,135,width-40,30),"Artist / Song / Charter / Length / Difficulty (1–7) · source = original rating; est. = chart estimate");
            var terms=query.Split(' ',StringSplitOptions.RemoveEmptyEntries);
            var rows=Plugin.Songs.Values.Where(s=>terms.All(t=>Normalize(s.Artist+" "+s.Title+" "+s.Author).Contains(Normalize(t),StringComparison.Ordinal)))
                .OrderBy(s=>byAuthor?s.Author:s.Artist,StringComparer.OrdinalIgnoreCase).ThenBy(s=>s.Title,StringComparer.OrdinalIgnoreCase).ToArray();
            int perPage=Math.Max(1,(int)((height-250)/36)),pages=Math.Max(1,(rows.Length+perPage-1)/perPage);page=Math.Clamp(page,0,pages-1);
            int i=0;
            foreach(var s in rows.Skip(page*perPage).Take(perPage))
            {
                string line=$"{s.Artist}  /  {s.Title}  /  {s.Author}  /  {(int)s.Duration/60}:{(int)s.Duration%60:00}  /  {s.DifficultyLabel}";
                Label(new Rect(40,175+i++*36,width-45,32),line);
            }
            float bottom=height-55;
            if(Button(new Rect(40,bottom,100,26),"Previous"))page=Math.Max(0,page-1);
            Label(new Rect(155,bottom,width-320,26),$"{rows.Length} installed matches · Page {page+1}/{pages}");
            if(Button(new Rect(width-120,bottom,100,26),"Next"))page=Math.Min(pages-1,page+1);
            Label(new Rect(40,height-12,width-45,25),notice);
        }
        catch(Exception ex){visible=false;Plugin.Logger.LogWarning("Catalog panel: "+ex.Message);}
    }
    void LaunchCatalog()
    {
        if((DateTime.UtcNow-lastLaunch).TotalSeconds<3)return;
        try
        {
            var folder=Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location)!;
            using var doc=JsonDocument.Parse(File.ReadAllText(Path.Combine(folder,"catalog-launcher.json")));
            string exe=doc.RootElement.GetProperty("pythonw").GetString()!,script=doc.RootElement.GetProperty("script").GetString()!;
            if(!File.Exists(exe)||!File.Exists(script))throw new Exception("Open Find songs in the companion; its launcher path needs updating.");
            var start=new ProcessStartInfo(exe){UseShellExecute=false,WorkingDirectory=Path.GetDirectoryName(script)!,CreateNoWindow=true};
            start.ArgumentList.Add("-X");start.ArgumentList.Add("utf8");start.ArgumentList.Add(script);
            if(!string.IsNullOrWhiteSpace(query)){start.ArgumentList.Add("--query");start.ArgumentList.Add(query);}
            Process.Start(start);lastLaunch=DateTime.UtcNow;notice="Catalog opened in a desktop window. Return here after adding songs; restart the game to load them.";
        }
        catch(Exception ex){notice=ex.Message;}
    }
}
