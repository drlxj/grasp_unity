/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * Licensed under the Oculus SDK License Agreement (the "License");
 * you may not use the Oculus SDK except in compliance with the License,
 * which is provided at the time of installation or download, or which
 * otherwise accompanies this software in either electronic or hard copy form.
 *
 * You may obtain a copy of the License at
 *
 * https://developer.oculus.com/licenses/oculussdk/
 *
 * Unless required by applicable law or agreed to in writing, the Oculus SDK
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace Oculus.VR.Editor
{
    public interface IOVRPluginInfoSupplier
    {
        bool IsOVRPluginOpenXRActivated();
        bool IsOVRPluginUnityProvidedActivated();
    }

    public class OVRPluginInfo : ScriptableObject
    {
        public const string PackageName = "com.meta.xr.sdk.core";

        private static readonly IOVRPluginInfoSupplier Supplier = new OVRPluginInfoOpenXR();

        public static bool IsOVRPluginOpenXRActivated() => Supplier.IsOVRPluginOpenXRActivated();

        public static bool IsOVRPluginUnityProvidedActivated() => Supplier.IsOVRPluginUnityProvidedActivated();

        /// <summary>
        /// Resolves the asset path to this script. Avoids MonoScript.FromScriptableObject(CreateInstance) which can
        /// return an empty path, and does not use MonoScript.FindScriptFromType (not available on older Unity).
        /// </summary>
        internal static string GetOVRPluginInfoScriptAssetPath()
        {
            foreach (string guid in AssetDatabase.FindAssets("OVRPluginInfo"))
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                if (!path.EndsWith("OVRPluginInfo.cs", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                var ms = AssetDatabase.LoadAssetAtPath<MonoScript>(path);
                if (ms != null && ms.GetClass() == typeof(OVRPluginInfo))
                {
                    return path;
                }
            }

            var so = CreateInstance(typeof(OVRPluginInfo));
            var script = MonoScript.FromScriptableObject(so);
            UnityEngine.Object.DestroyImmediate(so);
            var fallbackPath = script != null ? AssetDatabase.GetAssetPath(script) : null;
            if (!string.IsNullOrWhiteSpace(fallbackPath))
            {
                return fallbackPath;
            }

            var packageInfo =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(OVRPluginInfo).Assembly);
            if (packageInfo != null && !string.IsNullOrEmpty(packageInfo.assetPath))
            {
                return $"{packageInfo.assetPath}/Editor/OVRPluginInfo.cs";
            }

            return null;
        }

        public static string GetUtilitiesRootPath()
        {
            string assetPath = GetOVRPluginInfoScriptAssetPath();
            if (string.IsNullOrWhiteSpace(assetPath))
            {
                throw new DirectoryNotFoundException("Unable to resolve OVRPluginInfo.cs asset path.");
            }

            var editorDir = Directory.GetParent(assetPath);
            if (editorDir == null)
            {
                throw new DirectoryNotFoundException($"Unable to find parent directory of {assetPath}");
            }

            string editorPath = editorDir.FullName;

            var ovrDir = Directory.GetParent(editorPath);
            if (ovrDir == null)
            {
                throw new DirectoryNotFoundException($"Unable to find parent directory of {editorPath}");
            }

            return ovrDir.FullName;
        }

        public static UnityEditor.PackageManager.PackageInfo GetUtilitiesPackageInfo()
        {
            string assetPath = GetOVRPluginInfoScriptAssetPath();
            if (string.IsNullOrWhiteSpace(assetPath))
            {
                return null;
            }

            return UnityEditor.PackageManager.PackageInfo.FindForAssetPath(assetPath);
        }

        public static bool IsInsidePackageDistribution()
        {
            string assetPath = GetOVRPluginInfoScriptAssetPath();
            if (string.IsNullOrWhiteSpace(assetPath))
            {
                return true;
            }

            return assetPath.StartsWith("Packages\\", StringComparison.InvariantCultureIgnoreCase) ||
                    assetPath.StartsWith("Packages/", StringComparison.InvariantCultureIgnoreCase);
        }

        public static string GetPluginRootPath()
        {
            if (IsInsidePackageDistribution())
            {
                return Path.Combine("Packages", PackageName, "Plugins");
            }
            else
            {
                return Path.Combine("Assets", "Oculus", "VR", "Plugins");
            }
        }

        public static bool IsCoreSDKModifiable()
        {
            return !IsInsidePackageDistribution() ||
                GetUtilitiesPackageInfo().source == UnityEditor.PackageManager.PackageSource.Local;
        }

        private class OVRPluginInfoStub : IOVRPluginInfoSupplier
        {
            public bool IsOVRPluginOpenXRActivated() => true;

            public bool IsOVRPluginUnityProvidedActivated() => false;
        }
    }
}
