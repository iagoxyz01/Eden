// Slices a SpriteForge sheet with the current Sprite Editor API. TextureImporter.spritesheet is
// obsolete in Unity 6, so it is not used here.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.U2D.Sprites;
using UnityEngine;

namespace SpriteForge.Editor
{
    public static class SpriteForgeImporter
    {
        const string Menu = "Assets/SpriteForge/Import Sprites";
        const string Suffix = ".unity.json";

        [Serializable] class SpriteData { public string name; public float x, y, w, h, pivotX, pivotY; }
        [Serializable] class ClipData { public string name; public bool loop; public string[] sprites; public int[] durations; }
        [Serializable] class SheetData
        {
            public string schema, image;
            public bool pixelArt;
            public float pixelsPerUnit;
            public SpriteData[] sprites;
            public ClipData[] clips;
        }

        [MenuItem(Menu, true)]
        static bool CanImport() => Selected().Any();

        [MenuItem(Menu)]
        static void Import()
        {
            foreach (var path in Selected().ToList())
                ImportSheet(path);
        }

        static IEnumerable<string> Selected() =>
            Selection.objects.Select(AssetDatabase.GetAssetPath).Where(p => p.EndsWith(Suffix));

        static void ImportSheet(string jsonPath)
        {
            var data = JsonUtility.FromJson<SheetData>(File.ReadAllText(jsonPath));
            if (data == null || data.schema != "spriteforge.unity.v1")
            {
                Debug.LogError($"SpriteForge: {jsonPath} has an unknown format");
                return;
            }
            var folder = Path.GetDirectoryName(jsonPath).Replace('\\', '/');
            var texturePath = $"{folder}/{Path.GetFileName(data.image)}";
            if (AssetImporter.GetAtPath(texturePath) is not TextureImporter importer)
            {
                Debug.LogError($"SpriteForge: texture not found at {texturePath}");
                return;
            }

            importer.textureType = TextureImporterType.Sprite;
            importer.spriteImportMode = SpriteImportMode.Multiple;
            importer.spritePixelsPerUnit = data.pixelsPerUnit;
            importer.alphaIsTransparency = true;
            importer.mipmapEnabled = false;
            importer.maxTextureSize = 16384;
            if (data.pixelArt)
            {
                importer.filterMode = FilterMode.Point;
                importer.textureCompression = TextureImporterCompression.Uncompressed;
            }
            importer.SaveAndReimport();

            var factories = new SpriteDataProviderFactories();
            factories.Init();
            var provider = factories.GetSpriteEditorDataProviderFromObject(importer);
            provider.InitSpriteEditorDataProvider();
            // Reuse the ids of sprites that already exist, so scene references survive a reimport.
            var known = provider.GetSpriteRects().GroupBy(r => r.name).ToDictionary(g => g.Key, g => g.First().spriteID);
            var rects = data.sprites.Select(s => new SpriteRect
            {
                name = s.name,
                rect = new Rect(s.x, s.y, s.w, s.h),
                alignment = SpriteAlignment.Custom,
                pivot = new Vector2(s.pivotX, s.pivotY),
                spriteID = known.TryGetValue(s.name, out var id) ? id : GUID.Generate(),
            }).ToArray();
            provider.SetSpriteRects(rects);
            provider.GetDataProvider<ISpriteNameFileIdDataProvider>()
                ?.SetNameFileIdPairs(rects.Select(r => new SpriteNameFileIdPair(r.name, r.spriteID)));
            provider.Apply();
            ((AssetImporter)provider.targetObject).SaveAndReimport();

            CreateClips(data, folder, texturePath);
            Debug.Log($"SpriteForge: {rects.Length} sprites imported from {data.image}");
        }

        static void CreateClips(SheetData data, string folder, string texturePath)
        {
            var animated = data.clips.Where(c => c.sprites.Length > 1).ToList();
            if (animated.Count == 0) return;
            if (!AssetDatabase.IsValidFolder($"{folder}/Animations"))
                AssetDatabase.CreateFolder(folder, "Animations");
            var sprites = AssetDatabase.LoadAllAssetsAtPath(texturePath).OfType<Sprite>()
                .ToDictionary(s => s.name);
            var binding = EditorCurveBinding.PPtrCurve("", typeof(SpriteRenderer), "m_Sprite");
            foreach (var source in animated)
            {
                var path = $"{folder}/Animations/{source.name}.anim";
                var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(path);
                var isNew = clip == null;
                if (isNew) clip = new AnimationClip();
                clip.frameRate = 100;
                var keys = new List<ObjectReferenceKeyframe>();
                var time = 0f;
                for (var i = 0; i < source.sprites.Length; i++)
                {
                    keys.Add(new ObjectReferenceKeyframe { time = time, value = sprites[source.sprites[i]] });
                    time += source.durations[i] / 1000f;
                }
                // The closing key holds the last frame for its full duration.
                keys.Add(new ObjectReferenceKeyframe { time = time - 1f / clip.frameRate, value = keys[^1].value });
                AnimationUtility.SetObjectReferenceCurve(clip, binding, keys.ToArray());
                var settings = AnimationUtility.GetAnimationClipSettings(clip);
                settings.loopTime = source.loop;
                AnimationUtility.SetAnimationClipSettings(clip, settings);
                if (isNew) AssetDatabase.CreateAsset(clip, path);
                else EditorUtility.SetDirty(clip);
            }
            AssetDatabase.SaveAssets();
        }
    }
}
