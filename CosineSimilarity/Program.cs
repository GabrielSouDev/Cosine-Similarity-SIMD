// Projeto criado para estudo de comportamento de Cosine Similarity com embeddings em determinadas faixas de ruido.
// Faixa de ruido representa grau de similaridade entre embeddings (vetores) Mockados.

using System.Diagnostics;
using System.Numerics;

Random rnd = new();

// 1. Criando Mock -> Dictionary<int,double[][]>
// * Chave (int): percentual de ruido aplicado.
// * Valor (double[][]): array de embedding (array de arrays) gerado nesta faixa de ruido.

int[] porcentages = { 1, 3, 73, 54, 24, 12, 97 }; // <- Criar novos graus de similaridade, basta alterar o array ao lado.

Console.WriteLine("* Criação de Mock inicializada.");
Stopwatch sw = Stopwatch.StartNew();

var embeddingsMock = CreateMock(porcentages, length: 1500, tries: 10000);
embeddingsMock.Item1 = InputNoise(embeddingsMock.Item1);
embeddingsMock.Item2 = InputNoise(embeddingsMock.Item2);

sw.Stop();
Console.WriteLine($"Finalizado: {sw.ElapsedMilliseconds} ms)");

// 2. Criando Dictionaries de metodos que calculam media para cada faixa de ruido -> Dictionary<int, Func<double>>
// * Chave (int): percentual de ruido aplicado.
// * Valor (Func<double>): Metodo engatilhado para calcular media utilizando embeddings dentro da faixa de ruido.

var avgSimilarityFuncs = CreateDictionaryFunc(embeddingsMock.Item1, embeddingsMock.Item2, AverageOfTries);
var avgSimilarityFuncsSIMD = CreateDictionaryFunc(embeddingsMock.Item1, embeddingsMock.Item2, AverageOfTriesSIMD);

// 3. Execução de Dictionaries de metodo de medias -> Dictionary<int, Func<double>>

Console.WriteLine();
Console.WriteLine("[#] Sem SIMD");
Console.WriteLine($"    * Mêedia de Cosine Similarity de A e B em determinadas faixas de ruido:");

foreach (var kvp in avgSimilarityFuncs)
{
    sw = Stopwatch.StartNew();
    var result = kvp.Value();
    sw.Stop();

    Console.WriteLine($"{kvp.Key:F2} % de ruido = {result * 100:F2} % de similaridade - {result} (tempo: {sw.ElapsedMilliseconds} ms)");
}

Console.WriteLine();
Console.WriteLine("[#] Com SIMD");
Console.WriteLine($"    * Mêdia de Cosine Similarity de A e B em determinadas faixas de ruido:");

foreach (var kvp in avgSimilarityFuncsSIMD)
{
    sw = Stopwatch.StartNew();
    var result = kvp.Value();
    sw.Stop();

    Console.WriteLine($"{kvp.Key:F2} % de ruido = {result * 100:F2} % de similaridade - {result} (tempo: {sw.ElapsedMilliseconds} ms)");
}

// Metodos de Média de Cosine Similarity em arrays de embeddings com ruido semelhante.
// Input (double[][] a, double[][] b): array de embeddings A e array de embeddings B.
// Output double: media de similaridade entre embeddings.
double AverageOfTries(double[][] a, double[][] b)
{
    if (a.Length != b.Length) throw new ArgumentException("Tamanho dos vetores necessitam ser iguais!");

    double sum = 0;
    for (int i = 0; i < a.Length; i++)
        sum += CosineSimilarity(a[i], b[i]);

    return sum / a.Length;
}

double AverageOfTriesSIMD(double[][] a, double[][] b)
{
    if (a.Length != b.Length) throw new ArgumentException("Tamanho dos vetores necessitam ser iguais!");

    double sum = 0;
    for (int i = 0; i < a.Length; i++)
        sum += CosineSimilaritySIMD(a[i], b[i]);

    return sum / a.Length; 
}

// Cosine Similarity
double CosineSimilarity(double[] a, double[] b)
{
    if (a.Length != b.Length) throw new ArgumentException("Tamanho dos vetores necessitam ser iguais!");

    double dot = 0, magA = 0, magB = 0;
    for (var i = 0; i < a.Length; i++)
    {
        dot += a[i] * b[i];
        magA += a[i] * a[i];
        magB += b[i] * b[i];
    }

    return dot / (Math.Sqrt(magA) * Math.Sqrt(magB));
}

double CosineSimilaritySIMD(double[] a, double[] b)
{
    if (a.Length != b.Length) throw new ArgumentException("Tamanho dos vetores necessitam ser iguais!");

    int simdLength = Vector<double>.Count;
    int i = 0;

    var dotVec = Vector<double>.Zero;
    var magAVec = Vector<double>.Zero;
    var magBVec = Vector<double>.Zero;

    for (; i <= a.Length - simdLength; i += simdLength)
    {
        var va = new Vector<double>(a, i);
        var vb = new Vector<double>(b, i);

        dotVec += va * vb;
        magAVec += va * va;
        magBVec += vb * vb;
    }

    double dot = 0, magA = 0, magB = 0;
    for (int j = 0; j < simdLength; j++)
    {
        dot += dotVec[j];
        magA += magAVec[j];
        magB += magBVec[j];
    }

    for (; i < a.Length; i++)
    {
        dot += a[i] * b[i];
        magA += a[i] * a[i];
        magB += b[i] * b[i];
    }

    return dot / (Math.Sqrt(magA) * Math.Sqrt(magB));
}

// Mock - Embeddings
(Dictionary<int, double[][]>, Dictionary<int, double[][]>) CreateMock(int[] porcentages, int length, int tries)
{
    var mock = porcentages.ToDictionary(p => p, p => NewEmbeddingMatriz(length, tries));

    var copy = mock.ToDictionary(
        kvp => kvp.Key,
        kvp => kvp.Value.Select(arr => arr.ToArray()).ToArray()
    );

    return (mock, copy);
}

double[][] NewEmbeddingMatriz(int length, int tries)
{
    var embedding = new double[tries][];
    for (var i = 0; i < tries; i++)
    {
        embedding[i] = Enumerable.Range(0, length)
                                 .Select(_ => rnd.NextDouble() * 2 - 1)
                                 .ToArray();
    }
    return embedding;
}

Dictionary<int, double[][]> InputNoise(Dictionary<int, double[][]> embeddings)
{
    foreach (var emb in embeddings)
    {
        var embedding = emb.Value;
        for (var i = 0; i < embedding.Length; i++)
        {
            var noise = Math.Clamp(emb.Key, 0, 100);
            int noiseRange = (int)((noise / 100.0) * embedding[i].Length);

            var indices = Enumerable.Range(0, embedding[i].Length)
                                    .OrderBy(_ => rnd.Next())
                                    .Take(noiseRange);

            foreach (var idx in indices)
                embedding[i][idx] = rnd.NextDouble() * 2 - 1;
        }
    }
    return embeddings;
}

// Mock - Dictionary Functions
Dictionary<int, Func<double>> CreateDictionaryFunc(Dictionary<int, double[][]> a, Dictionary<int, double[][]> b, Func<double[][], double[][], double> func)
{
    if (a.Count != b.Count) throw new ArgumentException("Tamanho dos vetores necessitam ser iguais!");

    return a.Where(kvp => b.ContainsKey(kvp.Key))
            .ToDictionary(kvp => kvp.Key, kvp => (Func<double>)(() => func(a[kvp.Key], b[kvp.Key])));
}


//Simplificação - Metodos Isolados (sem SIMD)
//double DotProduct(double[] a, double[] b)
//{
//    var sum = 0.0;
//    for (var i = 0; i < a.Length; i++)
//    {
//        sum += a[i] * b[i];
//    }
//    return sum;
//}

//double Magnitude(double[] x)
//{
//    var magnitude = 0.0;

//    for (var i = 0; i < x.Length; i++)
//    {
//        magnitude += x[i] * x[i];
//    }

//    return Math.Sqrt(magnitude);
//}

//double CosineSimilarityFinnaly(double[] a, double[] b)
//{
//    if (a.Length != b.Length) throw new ArgumentException("Tamanho dos vetores necessitam ser iguais!");

//    var dot = DotProduct(a, b);

//    var MagnitudeA = Magnitude(a);
//    var MagnitudeB = Magnitude(b);
//    var totalMagnitude = MagnitudeA * MagnitudeB;

//    return dot / totalMagnitude;
//}
