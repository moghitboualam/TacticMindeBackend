package com.tactimind.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.tactimind.dto.PlayerDTO;
import com.tactimind.model.Formation;
import com.tactimind.model.Player;
import com.tactimind.repository.FormationRepository;
import com.tactimind.repository.PlayerRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class PlayerService {

    private final PlayerRepository playerRepository;
    private final FormationRepository formationRepository;
    private final ObjectMapper objectMapper;

    public List<PlayerDTO> getAllPlayers() {
        return playerRepository.findAll().stream()
                .map(this::mapToDTO)
                .collect(Collectors.toList());
    }

    public PlayerDTO updatePlayerLock(Long id, Boolean locked) {
        Player player = playerRepository.findById(id)
                .orElseThrow(() -> new RuntimeException("Player not found"));
        player.setLocked(locked);
        return mapToDTO(playerRepository.save(player));
    }

    public PlayerDTO updatePlayerPosition(Long id, Double x, Double y) {
        Player player = playerRepository.findById(id)
                .orElseThrow(() -> new RuntimeException("Player not found"));
        player.setX(x);
        player.setY(y);
        return mapToDTO(playerRepository.save(player));
    }

    public List<PlayerDTO> optimizeLineup() {
        // Simplified optimization logic: 
        // Just unlock everyone not explicitly locked, maybe bump synergy slightly if we had logic for it.
        // For now, it just returns the current list. In a real app, this would apply AI algorithms.
        return getAllPlayers();
    }

    public List<String> getAvailableFormations() {
        return formationRepository.findAll().stream()
                .map(Formation::getName)
                .collect(Collectors.toList());
    }

    public List<PlayerDTO> applyFormation(String formationName) {
        Formation formation = formationRepository.findByName(formationName)
                .orElseThrow(() -> new RuntimeException("Formation not found"));
        
        List<Player> players = playerRepository.findAll();
        
        try {
            // Assume JSON is a map of position indexes to {x, y}
            // Format: {"0": {"x": 50, "y": 90}, "1": {"x": 20, "y": 70}, ...}
            Map<String, Map<String, Double>> positions = objectMapper.readValue(
                    formation.getPositionsJson(),
                    new TypeReference<Map<String, Map<String, Double>>>() {}
            );

            // Apply positions sequentially to players (assuming 11 players in DB)
            int index = 0;
            for (Player player : players) {
                if (!player.getLocked()) { // Don't move locked players
                    Map<String, Double> pos = positions.get(String.valueOf(index));
                    if (pos != null) {
                        player.setX(pos.get("x"));
                        player.setY(pos.get("y"));
                    }
                }
                index++;
            }
            playerRepository.saveAll(players);
            
        } catch (JsonProcessingException e) {
            throw new RuntimeException("Error parsing formation JSON", e);
        }
        
        return getAllPlayers();
    }

    private PlayerDTO mapToDTO(Player player) {
        return PlayerDTO.builder()
                .id(player.getId())
                .name(player.getName())
                .position(player.getPosition())
                .rating(player.getRating())
                .x(player.getX())
                .y(player.getY())
                .locked(player.getLocked())
                .synergy(player.getSynergy())
                .club(player.getClub())
                .age(player.getAge())
                .nationality(player.getNationality())
                .build();
    }
}
