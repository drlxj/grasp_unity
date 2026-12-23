/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * Minimal runtime stub for embedded/incomplete com.meta.xr.sdk.audio copies.
 * Full SDK loads from Resources; see Meta XR Audio documentation.
 */

using UnityEngine;

/// <summary>
/// Project-level Meta XR Audio settings (voice limit, etc.).
/// Official package loads <c>Assets/Resources/MetaXRAudioSettings.asset</c> on first access.
/// </summary>
public class MetaXRAudioSettings : ScriptableObject
{
    private const string ResourcePath = "MetaXRAudioSettings";

    private static MetaXRAudioSettings _instance;

    /// <summary>Singleton used by editor native plugin GUI and runtime audio setup.</summary>
    public static MetaXRAudioSettings Instance
    {
        get
        {
            if (_instance == null)
            {
                _instance = Resources.Load<MetaXRAudioSettings>(ResourcePath);
                if (_instance == null)
                {
                    _instance = CreateInstance<MetaXRAudioSettings>();
                    _instance.voiceLimit = 64;
                }
            }

            return _instance;
        }
    }

    [Tooltip("Max spatialized voices (mono/ambisonic). Official default is project-specific.")]
    public int voiceLimit = 64;
}
